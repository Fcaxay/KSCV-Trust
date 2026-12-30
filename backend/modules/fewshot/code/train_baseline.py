"""Train and evaluate the Baseline (ResNet-18 + Linear Fine-Tuning) on mini-ImageNet."""

import argparse
from contextlib import nullcontext
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.mini_imagenet import (
    CategoriesSampler,
    MiniImageNetDataset,
    get_transforms,
    split_episode,
)
from models.baseline_resnet18 import BaselineResNet18
from utils import (
    AverageMeter,
    compute_confidence_interval,
    count_parameters,
    ensure_dir,
    get_device,
    load_checkpoint,
    save_checkpoint,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Baseline ResNet18 and evaluate via support-set fine-tuning."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_episodes", type=int, default=600)
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--q_query", type=int, default=15)
    parser.add_argument("--ft_steps", type=int, default=50)
    parser.add_argument("--ft_lr", type=float, default=0.01)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _make_grad_scaler(enabled: bool):
    if not enabled:
        return torch.cuda.amp.GradScaler(enabled=False)
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _autocast_ctx(enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast("cuda", enabled=True)
    except (TypeError, AttributeError):
        return torch.cuda.amp.autocast(enabled=True)


@torch.no_grad()
def evaluate_val_episodic(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    n_way: int,
    k_shot: int,
    q_query: int,
) -> float:
    """Fast episodic 5-way 5-shot ProtoNet evaluation on extracted features."""
    model.eval()
    acc_meter = AverageMeter()
    for batch_images, _ in val_loader:
        batch_images = batch_images.to(device, non_blocking=True)
        feats = model.extract_features(batch_images)
        support_f, support_y, query_f, query_y = split_episode(
            feats, n_way, k_shot, q_query
        )
        support_z = F.normalize(support_f, dim=1)
        query_z = F.normalize(query_f, dim=1)

        protos = []
        for c in range(n_way):
            protos.append(support_z[support_y == c].mean(dim=0))
        protos = F.normalize(torch.stack(protos, dim=0), dim=1)

        sims = query_z @ protos.t()
        preds = sims.argmax(dim=1)
        acc = (preds == query_y).float().mean().item() * 100.0
        acc_meter.update(acc)
    return float(acc_meter.avg)


def evaluate_test_finetune(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    n_way: int,
    k_shot: int,
    q_query: int,
    ft_steps: int,
    ft_lr: float,
) -> tuple[float, float, float]:
    """Freeze backbone and train a fresh linear head per episode on support features."""
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    episode_accs: list[float] = []
    episode_times_ms: list[float] = []

    for batch_images, _ in test_loader:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        batch_images = batch_images.to(device, non_blocking=True)
        with torch.no_grad():
            feats = model.extract_features(batch_images)

        support_f, support_y, query_f, query_y = split_episode(
            feats, n_way, k_shot, q_query
        )

        head = nn.Linear(model.feat_dim, n_way).to(device)
        ft_opt = torch.optim.Adam(head.parameters(), lr=ft_lr)
        head.train()
        for _ in range(ft_steps):
            ft_opt.zero_grad()
            loss_s = F.cross_entropy(head(support_f), support_y)
            loss_s.backward()
            ft_opt.step()

        head.eval()
        with torch.no_grad():
            logits_q = head(query_f)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        acc = (logits_q.argmax(dim=1) == query_y).float().mean().item() * 100.0
        episode_accs.append(acc)
        episode_times_ms.append((t1 - t0) * 1000.0)

    acc_mean, acc_ci95 = compute_confidence_interval(episode_accs)
    ms_per_episode = float(sum(episode_times_ms) / max(len(episode_times_ms), 1))
    return acc_mean, acc_ci95, ms_per_episode


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    use_amp = device.type == "cuda"

    ensure_dir(args.save_dir)
    logs_dir = ensure_dir(os.path.join(args.output_dir, "logs"))
    metrics_dir = ensure_dir(os.path.join(args.output_dir, "metrics"))

    train_ds = MiniImageNetDataset(
        args.data_dir, split="train", transform=get_transforms("train")
    )
    val_ds = MiniImageNetDataset(
        args.data_dir, split="val", transform=get_transforms("val")
    )
    test_ds = MiniImageNetDataset(
        args.data_dir, split="test", transform=get_transforms("test")
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_sampler = CategoriesSampler(
        val_ds.labels,
        n_batch=60,
        n_way=args.n_way,
        n_per=args.k_shot + args.q_query,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = BaselineResNet18(num_classes=train_ds.num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = nn.CrossEntropyLoss()
    scaler = _make_grad_scaler(use_amp)

    ckpt_path = os.path.join(args.save_dir, "baseline_resnet18.pth")
    log_path = os.path.join(logs_dir, "baseline_resnet18_log.json")
    metrics_path = os.path.join(metrics_dir, "baseline_resnet18.json")

    history = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0

    print(f"[Baseline ResNet18] Training on {device} for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            acc = (logits.argmax(dim=1) == labels).float().mean().item() * 100.0
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))

        scheduler.step()

        val_acc = evaluate_val_episodic(
            model, val_loader, device, args.n_way, args.k_shot, args.q_query
        )

        history["epochs"].append(epoch)
        history["train_loss"].append(round(float(loss_meter.avg), 5))
        history["train_acc"].append(round(float(acc_meter.avg), 4))
        history["val_acc"].append(round(float(val_acc), 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "args": vars(args),
                },
                ckpt_path,
            )

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"train_loss={loss_meter.avg:.4f} train_acc={acc_meter.avg:.2f}% "
            f"val_acc={val_acc:.2f}% (best={best_val_acc:.2f}%)"
        )
        save_json(history, log_path)

    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_sampler = CategoriesSampler(
        test_ds.labels,
        n_batch=args.test_episodes,
        n_way=args.n_way,
        n_per=args.k_shot + args.q_query,
        seed=args.seed,
    )
    test_loader = DataLoader(
        test_ds,
        batch_sampler=test_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    acc_mean, acc_ci95, ms_per_episode = evaluate_test_finetune(
        model,
        test_loader,
        device,
        args.n_way,
        args.k_shot,
        args.q_query,
        args.ft_steps,
        args.ft_lr,
    )
    params_m = count_parameters(model)

    metrics = {
        "method": "Baseline (ResNet18 FT)",
        "backbone": "ResNet18",
        "n_way": args.n_way,
        "k_shot": args.k_shot,
        "acc_mean": round(float(acc_mean), 4),
        "acc_ci95": round(float(acc_ci95), 4),
        "params_m": round(float(params_m), 4),
        "ms_per_episode": round(float(ms_per_episode), 4),
    }
    save_json(metrics, metrics_path)
    print(
        f"[Baseline Test {args.n_way}-way {args.k_shot}-shot] "
        f"Acc = {acc_mean:.2f} +/- {acc_ci95:.2f}% | "
        f"Params = {params_m:.2f}M | Latency = {ms_per_episode:.2f} ms/ep"
    )


if __name__ == "__main__":
    main()
