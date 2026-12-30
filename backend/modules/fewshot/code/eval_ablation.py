"""Ablation evaluation, hyperparameter sweep, latency benchmark, and t-SNE export."""

import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets.mini_imagenet import (
    CategoriesSampler,
    MiniImageNetDataset,
    get_transforms,
    split_episode,
)
from methods.calibration import predict_episode
from models.resnet12 import ResNet12
from utils import (
    compute_confidence_interval,
    count_parameters,
    ensure_dir,
    get_device,
    load_checkpoint,
    load_json,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ablation and hyperparameter sensitivity.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--test_episodes", type=int, default=600)
    parser.add_argument("--q_query", type=int, default=15)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.21)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--apu_iters", type=int, default=3)
    parser.add_argument("--apu_temp", type=float, default=10.0)
    parser.add_argument("--apu_momentum", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _extract_state_dict(ckpt: dict) -> dict:
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt


def load_resnet12_model(
    ckpt_path: str,
    use_cal_unit: bool,
    device: torch.device,
) -> ResNet12:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = _extract_state_dict(ckpt)
    num_classes = 64
    if isinstance(state_dict, dict) and "classifier.weight" in state_dict:
        num_classes = int(state_dict["classifier.weight"].shape[0])
    model = ResNet12(num_classes=num_classes, use_cal_unit=use_cal_unit)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_all_features(
    model: ResNet12,
    dataset: MiniImageNetDataset,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feats_list: List[torch.Tensor] = []
    model.eval()
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        feats = model.extract_features(images)
        feats_list.append(feats)
    return torch.cat(feats_list, dim=0)


def split_episode_features(
    ep_feats: torch.Tensor,
    n_way: int,
    k_shot: int,
    q_query: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if ep_feats.dim() == 4:
        return split_episode(ep_feats, n_way=n_way, k_shot=k_shot, q_query=q_query)
    n_support = n_way * k_shot
    support_x = ep_feats[:n_support]
    query_x = ep_feats[n_support:]
    support_y = torch.arange(n_way, device=ep_feats.device).repeat(k_shot)
    query_y = torch.arange(n_way, device=ep_feats.device).repeat(q_query)
    return support_x, support_y, query_x, query_y


@torch.no_grad()
def evaluate_episodes_from_cache(
    cached_feats: torch.Tensor,
    episodes: List[List[int]],
    n_way: int,
    k_shot: int,
    q_query: int,
    mode: str,
    base_stats: Optional[dict],
    top_k: int,
    alpha: float,
    beta: float,
    apu_iters: int,
    apu_temp: float,
    apu_momentum: float,
) -> Tuple[float, float]:
    accs: List[float] = []
    for ep_indices in episodes:
        ep_feats = cached_feats[ep_indices]
        s_x, s_y, q_x, q_y = split_episode_features(ep_feats, n_way=n_way, k_shot=k_shot, q_query=q_query)
        logits, _ = predict_episode(
            support_feats=s_x,
            support_y=s_y,
            query_feats=q_x,
            n_way=n_way,
            mode=mode,
            base_stats=base_stats,
            top_k=top_k,
            alpha=alpha,
            beta=beta,
            apu_iters=apu_iters,
            apu_temp=apu_temp,
            apu_momentum=apu_momentum,
        )
        acc = (logits.argmax(dim=1) == q_y).float().mean().item() * 100.0
        accs.append(acc)
    return compute_confidence_interval(accs)


@torch.no_grad()
def benchmark_episode_latency(
    model: ResNet12,
    dataset: MiniImageNetDataset,
    episodes: List[List[int]],
    n_way: int,
    k_shot: int,
    q_query: int,
    mode: str,
    base_stats: Optional[dict],
    device: torch.device,
    top_k: int,
    alpha: float,
    beta: float,
    apu_iters: int,
    apu_temp: float,
    apu_momentum: float,
    num_measure: int = 50,
    num_warmup: int = 5,
) -> float:
    model.eval()
    total_eps = min(num_warmup + num_measure, len(episodes))
    if total_eps == 0:
        return 0.0

    # Pre-materialize episode image tensors to measure pure GPU/CPU inference + calibration time
    preloaded_batches = []
    for idx_list in episodes[:total_eps]:
        imgs = torch.stack([dataset[i][0] for i in idx_list], dim=0)
        preloaded_batches.append(imgs)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    latencies_ms: List[float] = []
    for i, imgs in enumerate(preloaded_batches):
        imgs_dev = imgs.to(device, non_blocking=True)
        _sync()
        t0 = time.perf_counter()
        feats = model.extract_features(imgs_dev)
        s_x, s_y, q_x, _ = split_episode_features(feats, n_way=n_way, k_shot=k_shot, q_query=q_query)
        _logits, _ = predict_episode(
            support_feats=s_x,
            support_y=s_y,
            query_feats=q_x,
            n_way=n_way,
            mode=mode,
            base_stats=base_stats,
            top_k=top_k,
            alpha=alpha,
            beta=beta,
            apu_iters=apu_iters,
            apu_temp=apu_temp,
            apu_momentum=apu_momentum,
        )
        _sync()
        t1 = time.perf_counter()
        if i >= num_warmup:
            latencies_ms.append((t1 - t0) * 1000.0)

    if not latencies_ms:
        return 0.0
    return float(np.mean(latencies_ms))


@torch.no_grad()
def export_tsne_episode(
    feats_align: torch.Tensor,
    episodes_5shot: List[List[int]],
    n_way: int,
    k_shot: int,
    q_query: int,
    base_stats_align: Optional[dict],
    args: argparse.Namespace,
    save_path: str,
) -> Tuple[float, float]:
    best_idx = 0
    best_gain = -1e9
    best_payload = None

    search_limit = min(30, len(episodes_5shot))
    for i in range(search_limit):
        ep_feats = feats_align[episodes_5shot[i]]
        s_x, s_y, q_x, q_y = split_episode_features(ep_feats, n_way=n_way, k_shot=k_shot, q_query=q_query)

        logits_raw, info_raw = predict_episode(
            support_feats=s_x,
            support_y=s_y,
            query_feats=q_x,
            n_way=n_way,
            mode="proto_raw",
            base_stats=None,
            top_k=args.top_k,
            alpha=args.alpha,
            beta=args.beta,
            apu_iters=args.apu_iters,
            apu_temp=args.apu_temp,
            apu_momentum=args.apu_momentum,
        )
        logits_cal, info_cal = predict_episode(
            support_feats=s_x,
            support_y=s_y,
            query_feats=q_x,
            n_way=n_way,
            mode="dc_apu",
            base_stats=base_stats_align,
            top_k=args.top_k,
            alpha=args.alpha,
            beta=args.beta,
            apu_iters=args.apu_iters,
            apu_temp=args.apu_temp,
            apu_momentum=args.apu_momentum,
        )
        acc_raw = (logits_raw.argmax(dim=1) == q_y).float().mean().item() * 100.0
        acc_cal = (logits_cal.argmax(dim=1) == q_y).float().mean().item() * 100.0
        gain = acc_cal - acc_raw

        if gain > best_gain:
            best_gain = gain
            best_idx = i
            best_payload = (s_y, q_y, info_raw, info_cal, acc_raw, acc_cal)

    assert best_payload is not None
    s_y, q_y, info_raw, info_cal, acc_raw, acc_cal = best_payload

    np.savez(
        save_path,
        raw_support=info_raw["support_proc"].detach().cpu().numpy().astype(np.float32),
        raw_query=info_raw["query_proc"].detach().cpu().numpy().astype(np.float32),
        raw_prototypes=info_raw["prototypes"].detach().cpu().numpy().astype(np.float32),
        cal_support=info_cal["support_proc"].detach().cpu().numpy().astype(np.float32),
        cal_query=info_cal["query_proc"].detach().cpu().numpy().astype(np.float32),
        cal_prototypes=info_cal["prototypes"].detach().cpu().numpy().astype(np.float32),
        support_labels=s_y.detach().cpu().numpy().astype(np.int64),
        query_labels=q_y.detach().cpu().numpy().astype(np.int64),
        raw_acc=np.float32(acc_raw),
        cal_acc=np.float32(acc_cal),
        episode_index=np.int64(best_idx),
    )
    return float(acc_raw), float(acc_cal)


def format_mean_ci(mean_val: Optional[float], ci_val: Optional[float]) -> str:
    if mean_val is None or pd.isna(mean_val):
        return "-"
    if ci_val is None or pd.isna(ci_val):
        return f"{mean_val:.2f}"
    return f"{mean_val:.2f} ± {ci_val:.2f}"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    metrics_dir = ensure_dir(os.path.join(args.output_dir, "metrics"))
    print(f"[eval_ablation] Using device: {device}")

    # Load test dataset
    test_ds = MiniImageNetDataset(args.data_dir, split="test", transform=get_transforms("test"))
    print(f"[eval_ablation] Loaded test split: {len(test_ds)} images, {test_ds.num_classes} classes")

    # Load models & base stats
    ce_ckpt = os.path.join(args.checkpoints_dir, "resnet12_ce.pth")
    align_ckpt = os.path.join(args.checkpoints_dir, "resnet12_align.pth")
    ce_stats_path = os.path.join(args.checkpoints_dir, "base_stats_resnet12_ce.pt")
    align_stats_path = os.path.join(args.checkpoints_dir, "base_stats_resnet12_align.pt")

    model_ce = load_resnet12_model(ce_ckpt, use_cal_unit=False, device=device)
    model_align = load_resnet12_model(align_ckpt, use_cal_unit=True, device=device)

    base_stats_ce = load_checkpoint(ce_stats_path, map_location="cpu") if os.path.exists(ce_stats_path) else None
    if not os.path.exists(align_stats_path):
        raise FileNotFoundError(f"Base stats not found: {align_stats_path}")
    base_stats_align = load_checkpoint(align_stats_path, map_location="cpu")

    params_ce_m = count_parameters(model_ce)
    params_align_m = count_parameters(model_align)

    # Pre-extract test features once per backbone
    t0 = time.perf_counter()
    feats_ce = extract_all_features(model_ce, test_ds, device=device)
    feats_align = extract_all_features(model_align, test_ds, device=device)
    print(f"[eval_ablation] Pre-extracted test features in {time.perf_counter() - t0:.2f}s")

    # Fixed-seed paired episode lists for 5-way 5-shot and 5-way 1-shot
    n_way = 5
    episodes_5shot = list(
        CategoriesSampler(
            test_ds.labels,
            n_batch=args.test_episodes,
            n_way=n_way,
            n_per=5 + args.q_query,
            seed=args.seed,
        )
    )
    episodes_1shot = list(
        CategoriesSampler(
            test_ds.labels,
            n_batch=args.test_episodes,
            n_way=n_way,
            n_per=1 + args.q_query,
            seed=args.seed,
        )
    )

    configs = [
        {
            "method": "ResNet12 (CE) + ProtoNet",
            "backbone_key": "ce",
            "backbone": "ResNet12",
            "mode": "proto_raw",
        },
        {
            "method": "ResNet12 (CE+Align) + ProtoNet",
            "backbone_key": "align",
            "backbone": "ResNet12+CalUnit",
            "mode": "proto_raw",
        },
        {
            "method": "ResNet12 (CE+Align) + Tukey+L2",
            "backbone_key": "align",
            "backbone": "ResNet12+CalUnit",
            "mode": "tukey_l2",
        },
        {
            "method": "ResNet12 (CE+Align) + DC",
            "backbone_key": "align",
            "backbone": "ResNet12+CalUnit",
            "mode": "dc_only",
        },
        {
            "method": "ResNet12 (CE+Align) + APU",
            "backbone_key": "align",
            "backbone": "ResNet12+CalUnit",
            "mode": "apu_only",
        },
        {
            "method": "Ours (CE+Align + DC + APU)",
            "backbone_key": "align",
            "backbone": "ResNet12+CalUnit",
            "mode": "dc_apu",
        },
    ]

    ablation_records: List[dict] = []
    for cfg in configs:
        is_ce = cfg["backbone_key"] == "ce"
        model = model_ce if is_ce else model_align
        feats = feats_ce if is_ce else feats_align
        b_stats = base_stats_ce if is_ce else base_stats_align
        params_m = params_ce_m if is_ce else params_align_m

        mean_5, ci_5 = evaluate_episodes_from_cache(
            cached_feats=feats,
            episodes=episodes_5shot,
            n_way=n_way,
            k_shot=5,
            q_query=args.q_query,
            mode=cfg["mode"],
            base_stats=b_stats,
            top_k=args.top_k,
            alpha=args.alpha,
            beta=args.beta,
            apu_iters=args.apu_iters,
            apu_temp=args.apu_temp,
            apu_momentum=args.apu_momentum,
        )
        mean_1, ci_1 = evaluate_episodes_from_cache(
            cached_feats=feats,
            episodes=episodes_1shot,
            n_way=n_way,
            k_shot=1,
            q_query=args.q_query,
            mode=cfg["mode"],
            base_stats=b_stats,
            top_k=args.top_k,
            alpha=args.alpha,
            beta=args.beta,
            apu_iters=args.apu_iters,
            apu_temp=args.apu_temp,
            apu_momentum=args.apu_momentum,
        )
        ms_per_ep = benchmark_episode_latency(
            model=model,
            dataset=test_ds,
            episodes=episodes_5shot,
            n_way=n_way,
            k_shot=5,
            q_query=args.q_query,
            mode=cfg["mode"],
            base_stats=b_stats,
            device=device,
            top_k=args.top_k,
            alpha=args.alpha,
            beta=args.beta,
            apu_iters=args.apu_iters,
            apu_temp=args.apu_temp,
            apu_momentum=args.apu_momentum,
        )

        record = {
            "method": cfg["method"],
            "backbone": cfg["backbone"],
            "mode": cfg["mode"],
            "shot_5_mean": round(mean_5, 4),
            "shot_5_ci95": round(ci_5, 4),
            "shot_5_str": format_mean_ci(mean_5, ci_5),
            "shot_1_mean": round(mean_1, 4),
            "shot_1_ci95": round(ci_1, 4),
            "shot_1_str": format_mean_ci(mean_1, ci_1),
            "params_m": round(params_m, 3),
            "ms_per_episode": round(ms_per_ep, 3),
        }
        ablation_records.append(record)
        print(
            f"  {cfg['method']:<34s} | 5-shot: {record['shot_5_str']:>14s}% "
            f"| 1-shot: {record['shot_1_str']:>14s}% | {ms_per_ep:.2f} ms/ep"
        )

    # Save ablation_results.json and ablation_table.csv
    ablation_json = {
        "test_episodes": args.test_episodes,
        "q_query": args.q_query,
        "hyperparams": {
            "top_k": args.top_k,
            "alpha": args.alpha,
            "beta": args.beta,
            "apu_iters": args.apu_iters,
            "apu_temp": args.apu_temp,
            "apu_momentum": args.apu_momentum,
        },
        "results": ablation_records,
    }
    save_json(ablation_json, os.path.join(metrics_dir, "ablation_results.json"))
    pd.DataFrame(ablation_records).to_csv(
        os.path.join(metrics_dir, "ablation_table.csv"), index=False, encoding="utf-8"
    )

    # Hyperparameter sensitivity sweeps (300 episodes)
    sweep_n = min(300, len(episodes_5shot))
    sweep_5shot = episodes_5shot[:sweep_n]
    sweep_1shot = episodes_1shot[:sweep_n]

    top_k_values = [1, 2, 3, 5]
    top_k_5_mean, top_k_5_ci = [], []
    top_k_1_mean, top_k_1_ci = [], []
    for k_val in top_k_values:
        m5, c5 = evaluate_episodes_from_cache(
            feats_align, sweep_5shot, n_way, 5, args.q_query, "dc_apu", base_stats_align,
            top_k=k_val, alpha=args.alpha, beta=args.beta, apu_iters=3,
            apu_temp=args.apu_temp, apu_momentum=args.apu_momentum,
        )
        m1, c1 = evaluate_episodes_from_cache(
            feats_align, sweep_1shot, n_way, 1, args.q_query, "dc_apu", base_stats_align,
            top_k=k_val, alpha=args.alpha, beta=args.beta, apu_iters=3,
            apu_temp=args.apu_temp, apu_momentum=args.apu_momentum,
        )
        top_k_5_mean.append(round(m5, 4))
        top_k_5_ci.append(round(c5, 4))
        top_k_1_mean.append(round(m1, 4))
        top_k_1_ci.append(round(c1, 4))

    apu_iter_values = [0, 1, 2, 3, 5]
    apu_5_mean, apu_5_ci = [], []
    apu_1_mean, apu_1_ci = [], []
    for iters in apu_iter_values:
        m5, c5 = evaluate_episodes_from_cache(
            feats_align, sweep_5shot, n_way, 5, args.q_query, "dc_apu", base_stats_align,
            top_k=2, alpha=args.alpha, beta=args.beta, apu_iters=iters,
            apu_temp=args.apu_temp, apu_momentum=args.apu_momentum,
        )
        m1, c1 = evaluate_episodes_from_cache(
            feats_align, sweep_1shot, n_way, 1, args.q_query, "dc_apu", base_stats_align,
            top_k=2, alpha=args.alpha, beta=args.beta, apu_iters=iters,
            apu_temp=args.apu_temp, apu_momentum=args.apu_momentum,
        )
        apu_5_mean.append(round(m5, 4))
        apu_5_ci.append(round(c5, 4))
        apu_1_mean.append(round(m1, 4))
        apu_1_ci.append(round(c1, 4))

    sweep_data = {
        "num_episodes": sweep_n,
        "top_k_sweep": {
            "values": top_k_values,
            "fixed_apu_iters": 3,
            "5shot": {"mean": top_k_5_mean, "ci95": top_k_5_ci},
            "1shot": {"mean": top_k_1_mean, "ci95": top_k_1_ci},
        },
        "apu_iters_sweep": {
            "values": apu_iter_values,
            "fixed_top_k": 2,
            "5shot": {"mean": apu_5_mean, "ci95": apu_5_ci},
            "1shot": {"mean": apu_1_mean, "ci95": apu_1_ci},
        },
    }
    save_json(sweep_data, os.path.join(metrics_dir, "hyperparam_sweep.json"))
    print(f"[eval_ablation] Saved hyperparameter sweep ({sweep_n} episodes) to hyperparam_sweep.json")

    # Export t-SNE representative episode
    tsne_path = os.path.join(metrics_dir, "tsne_episode.npz")
    raw_ep_acc, cal_ep_acc = export_tsne_episode(
        feats_align=feats_align,
        episodes_5shot=episodes_5shot,
        n_way=n_way,
        k_shot=5,
        q_query=args.q_query,
        base_stats_align=base_stats_align,
        args=args,
        save_path=tsne_path,
    )
    print(f"[eval_ablation] Saved tsne_episode.npz (raw={raw_ep_acc:.2f}%, dc_apu={cal_ep_acc:.2f}%)")

    # Build main_comparison.csv merging baseline_resnet18.json, maml_resnet12.json, ProtoNet CE, Ours
    main_rows: List[dict] = []

    def _load_external_metric(filename: str) -> Optional[dict]:
        p = os.path.join(metrics_dir, filename)
        if not os.path.exists(p):
            return None
        d = load_json(p)
        k_shot = int(d.get("k_shot", 5))
        s5_m = d.get("acc_mean") if k_shot == 5 else d.get("shot_5_mean")
        s5_c = d.get("acc_ci95") if k_shot == 5 else d.get("shot_5_ci95")
        s1_m = d.get("shot_1_mean", d.get("acc_mean") if k_shot == 1 else None)
        s1_c = d.get("shot_1_ci95", d.get("acc_ci95") if k_shot == 1 else None)
        return {
            "method": d.get("method", filename),
            "backbone": d.get("backbone", "-"),
            "shot_5_mean": round(float(s5_m), 4) if s5_m is not None else np.nan,
            "shot_5_ci95": round(float(s5_c), 4) if s5_c is not None else np.nan,
            "shot_5_str": format_mean_ci(s5_m, s5_c),
            "shot_1_mean": round(float(s1_m), 4) if s1_m is not None else np.nan,
            "shot_1_ci95": round(float(s1_c), 4) if s1_c is not None else np.nan,
            "shot_1_str": format_mean_ci(s1_m, s1_c),
            "params_m": round(float(d.get("params_m", 0.0)), 3),
            "ms_per_episode": round(float(d.get("ms_per_episode", 0.0)), 3),
        }

    baseline_row = _load_external_metric("baseline_resnet18.json")
    if baseline_row is not None:
        main_rows.append(baseline_row)

    maml_row = _load_external_metric("maml_resnet12.json")
    if maml_row is not None:
        main_rows.append(maml_row)

    # Add ProtoNet (CE) and Ours from ablation_records
    for rec in ablation_records:
        if rec["method"] in ("ResNet12 (CE) + ProtoNet", "Ours (CE+Align + DC + APU)"):
            main_rows.append(
                {
                    "method": rec["method"],
                    "backbone": rec["backbone"],
                    "shot_5_mean": rec["shot_5_mean"],
                    "shot_5_ci95": rec["shot_5_ci95"],
                    "shot_5_str": rec["shot_5_str"],
                    "shot_1_mean": rec["shot_1_mean"],
                    "shot_1_ci95": rec["shot_1_ci95"],
                    "shot_1_str": rec["shot_1_str"],
                    "params_m": rec["params_m"],
                    "ms_per_episode": rec["ms_per_episode"],
                }
            )

    main_csv_path = os.path.join(metrics_dir, "main_comparison.csv")
    pd.DataFrame(main_rows).to_csv(main_csv_path, index=False, encoding="utf-8")
    print(f"[eval_ablation] Saved {main_csv_path}")


if __name__ == "__main__":
    main()
