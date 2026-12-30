"""Train ResNet-12 base backbone (CE or CE + Distribution Alignment + CalUnit) and compute base stats."""

import argparse
from contextlib import nullcontext
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.mini_imagenet import (
    CategoriesSampler,
    MiniImageNetDataset,
    get_transforms,
    split_episode,
)
from losses.align_loss import DistributionAlignmentLoss
from methods.calibration import compute_base_stats, predict_episode
from models.resnet12 import ResNet12
from utils import (
    AverageMeter,
    ensure_dir,
    get_device,
    load_checkpoint,
    save_checkpoint,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResNet12 base model and extract base class statistics."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_align_loss", action="store_true")
    parser.add_argument("--use_cal_unit", action="store_true")
    parser.add_argument("--lambda_align", type=float, default=0.2)
    parser.add_argument("--intra_weight", type=float, default=1.0)
    parser.add_argument("--inter_weight", type=float, default=0.5)
    parser.add_argument("--val_episodes", type=int, default=100)
    parser.add_argument("--save_name", type=str, default="resnet12_align")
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
def evaluate_val_proto(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    n_way: int = 5,
    k_shot: int = 5,
    q_query: int = 15,
) -> float:
    """Validate on novel val classes using proto_raw episodic accuracy."""
    model.eval()
    acc_meter = AverageMeter()
    for batch_images, _ in val_loader:
        batch_images = batch_images.to(device, non_blocking=True)
        feats = model.extract_features(batch_images)
        support_f, support_y, query_f, query_y = split_episode(
            feats, n_way, k_shot, q_query
        )
        logits_q, _ = predict_episode(
            support_f, support_y, query_f, n_way=n_way, mode="proto_raw"
        )
        acc = (logits_q.argmax(dim=1) == query_y).float().mean().item() * 100.0
        acc_meter.update(acc)
    return float(acc_meter.avg)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    use_amp = device.type == "cuda"

    ensure_dir(args.save_dir)
    logs_dir = ensure_dir(os.path.join(args.output_dir, "logs"))

    train_ds = MiniImageNetDataset(
        args.data_dir, split="train", transform=get_transforms("train")
    )
    val_ds = MiniImageNetDataset(
        args.data_dir, split="val", transform=get_transforms("val")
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
        n_batch=args.val_episodes,
        n_way=5,
        n_per=5 + 15,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = ResNet12(
        num_classes=train_ds.num_classes, use_cal_unit=args.use_cal_unit
    ).to(device)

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

    if args.use_align_loss:
        criterion = DistributionAlignmentLoss(
            lambda_align=args.lambda_align,
            intra_weight=args.intra_weight,
            inter_weight=args.inter_weight,
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    scaler = _make_grad_scaler(use_amp)

    ckpt_path = os.path.join(args.save_dir, f"{args.save_name}.pth")
    stats_path = os.path.join(args.save_dir, f"base_stats_{args.save_name}.pt")
    log_path = os.path.join(logs_dir, f"{args.save_name}_log.json")

    history = {
        "epochs": [],
        "train_total_loss": [],
        "train_ce_loss": [],
        "train_align_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0

    print(
        f"[{args.save_name}] Training on {device} | epochs={args.epochs} "
        f"| align_loss={args.use_align_loss} | cal_unit={args.use_cal_unit}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_meter = AverageMeter()
        ce_meter = AverageMeter()
        align_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(use_amp):
                if args.use_align_loss:
                    logits, features = model(images, return_features=True)
                    total_loss, ce_loss, align_loss = criterion(
                        logits, features, labels
                    )
                else:
                    logits = model(images, return_features=False)
                    ce_loss = criterion(logits, labels)
                    align_loss = torch.zeros((), device=device, dtype=ce_loss.dtype)
                    total_loss = ce_loss

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = images.size(0)
            acc = (logits.argmax(dim=1) == labels).float().mean().item() * 100.0
            total_meter.update(total_loss.item(), bs)
            ce_meter.update(ce_loss.item(), bs)
            align_meter.update(align_loss.item(), bs)
            acc_meter.update(acc, bs)

        scheduler.step()

        val_acc = evaluate_val_proto(model, val_loader, device)

        history["epochs"].append(epoch)
        history["train_total_loss"].append(round(float(total_meter.avg), 5))
        history["train_ce_loss"].append(round(float(ce_meter.avg), 5))
        history["train_align_loss"].append(round(float(align_meter.avg), 5))
        history["train_acc"].append(round(float(acc_meter.avg), 4))
        history["val_acc"].append(round(float(val_acc), 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "use_cal_unit": args.use_cal_unit,
                    "args": vars(args),
                },
                ckpt_path,
            )

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"total={total_meter.avg:.4f} ce={ce_meter.avg:.4f} "
            f"align={align_meter.avg:.4f} train_acc={acc_meter.avg:.2f}% "
            f"val_acc={val_acc:.2f}% (best={best_val_acc:.2f}%)"
        )
        save_json(history, log_path)

    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Use deterministic val transform on train split for clean base class statistics
    train_eval_ds = MiniImageNetDataset(
        args.data_dir, split="train", transform=get_transforms("val")
    )
    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    base_stats = compute_base_stats(
        model, train_eval_loader, device, beta=0.5, apply_tukey=True
    )
    torch.save(base_stats, stats_path)
    print(f"[{args.save_name}] Saved best checkpoint to {ckpt_path} and base stats to {stats_path}")


if __name__ == "__main__":
    main()
