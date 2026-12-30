"""Meta-train and evaluate FOMAML on ResNet-12 over mini-ImageNet."""

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from datasets.mini_imagenet import (
    CategoriesSampler,
    MiniImageNetDataset,
    get_transforms,
    split_episode,
)
from methods.maml import FOMAML
from models.resnet12 import ResNet12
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
        description="Meta-train and evaluate ResNet12 with FOMAML."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--episodes_per_epoch", type=int, default=100)
    parser.add_argument("--meta_batch_size", type=int, default=4)
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--q_query", type=int, default=15)
    parser.add_argument("--inner_lr", type=float, default=0.01)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--outer_lr", type=float, default=0.001)
    parser.add_argument("--val_episodes", type=int, default=100)
    parser.add_argument("--test_episodes", type=int, default=600)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def evaluate_maml(
    maml: FOMAML,
    loader: DataLoader,
    device: torch.device,
    n_way: int,
    k_shot: int,
    q_query: int,
    collect_details: bool = False,
) -> tuple[float, float, float]:
    """Evaluate FOMAML on episodic loader; returns (mean_acc, ci95, ms_per_episode)."""
    maml.eval()
    episode_accs: list[float] = []
    episode_times_ms: list[float] = []

    for batch_images, _ in loader:
        if collect_details and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        batch_images = batch_images.to(device, non_blocking=True)
        support_x, support_y, query_x, query_y = split_episode(
            batch_images, n_way, k_shot, q_query
        )
        _, acc_q, _ = maml.adapt_and_eval(
            support_x, support_y, query_x, query_y, train_mode=False
        )

        if collect_details and device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        episode_accs.append(float(acc_q))
        episode_times_ms.append((t1 - t0) * 1000.0)

    acc_mean, acc_ci95 = compute_confidence_interval(episode_accs)
    ms_per_episode = float(sum(episode_times_ms) / max(len(episode_times_ms), 1))
    return acc_mean, acc_ci95, ms_per_episode


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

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
    val_sampler = CategoriesSampler(
        val_ds.labels,
        n_batch=args.val_episodes,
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

    backbone = ResNet12(num_classes=train_ds.num_classes, use_cal_unit=False)
    maml = FOMAML(
        backbone,
        feat_dim=640,
        n_way=args.n_way,
        inner_lr=args.inner_lr,
        inner_steps=args.inner_steps,
    ).to(device)

    optimizer = torch.optim.Adam(maml.parameters(), lr=args.outer_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    ckpt_path = os.path.join(args.save_dir, "maml_resnet12.pth")
    log_path = os.path.join(logs_dir, "maml_resnet12_log.json")
    metrics_path = os.path.join(metrics_dir, "maml_resnet12.json")

    history = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0

    print(
        f"[FOMAML ResNet12] Meta-training on {device} for {args.epochs} epochs "
        f"({args.episodes_per_epoch} ep/epoch, meta_batch={args.meta_batch_size})..."
    )

    for epoch in range(1, args.epochs + 1):
        maml.train()
        train_sampler = CategoriesSampler(
            train_ds.labels,
            n_batch=args.episodes_per_epoch,
            n_way=args.n_way,
            n_per=args.k_shot + args.q_query,
            seed=args.seed + epoch,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )

        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        optimizer.zero_grad()
        accum_grads = {
            name: torch.zeros_like(p)
            for name, p in maml.named_parameters()
            if p.requires_grad
        }
        task_count = 0
        total_batches = len(train_loader)

        for ep_idx, (batch_images, _) in enumerate(train_loader):
            batch_images = batch_images.to(device, non_blocking=True)
            support_x, support_y, query_x, query_y = split_episode(
                batch_images, args.n_way, args.k_shot, args.q_query
            )
            loss_q, acc_q, grads = maml.adapt_and_eval(
                support_x, support_y, query_x, query_y, train_mode=True
            )

            for name, grad in grads.items():
                if grad is not None and name in accum_grads:
                    accum_grads[name].add_(grad)

            task_count += 1
            loss_meter.update(loss_q.item())
            acc_meter.update(float(acc_q))

            if task_count == args.meta_batch_size or (ep_idx + 1) == total_batches:
                for name, param in maml.named_parameters():
                    if param.requires_grad and name in accum_grads:
                        param.grad = accum_grads[name] / float(task_count)
                        accum_grads[name].zero_()
                torch.nn.utils.clip_grad_norm_(maml.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                task_count = 0

        scheduler.step()

        val_acc, _, _ = evaluate_maml(
            maml,
            val_loader,
            device,
            args.n_way,
            args.k_shot,
            args.q_query,
            collect_details=False,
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
                    "model_state_dict": maml.state_dict(),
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
    maml.load_state_dict(ckpt["model_state_dict"])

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

    acc_mean, acc_ci95, ms_per_episode = evaluate_maml(
        maml,
        test_loader,
        device,
        args.n_way,
        args.k_shot,
        args.q_query,
        collect_details=True,
    )
    params_m = count_parameters(maml)

    metrics = {
        "method": "MAML (ResNet12 FOMAML)",
        "backbone": "ResNet12",
        "n_way": args.n_way,
        "k_shot": args.k_shot,
        "acc_mean": round(float(acc_mean), 4),
        "acc_ci95": round(float(acc_ci95), 4),
        "params_m": round(float(params_m), 4),
        "ms_per_episode": round(float(ms_per_episode), 4),
    }
    save_json(metrics, metrics_path)
    print(
        f"[MAML Test {args.n_way}-way {args.k_shot}-shot] "
        f"Acc = {acc_mean:.2f} +/- {acc_ci95:.2f}% | "
        f"Params = {params_m:.2f}M | Latency = {ms_per_episode:.2f} ms/ep"
    )


if __name__ == "__main__":
    main()
