"""Few-shot feature calibration and adaptive prototype update algorithms."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def tukey_transform(x: Tensor, beta: float = 0.5, eps: float = 1e-6) -> Tensor:
    """Apply a signed Tukey power transform to stabilize feature distributions.

    Uses ``sign(x) * (|x| + eps) ** beta`` so negative features produced by
    LayerNorm or affine calibration layers never produce NaNs.
    """
    if beta == 1.0:
        return x
    return torch.sign(x) * torch.pow(torch.abs(x) + eps, beta)


def _compute_class_prototypes(
    features: Tensor,
    labels: Tensor,
    n_way: int,
) -> Tensor:
    """Compute L2-normalized class mean prototypes for classes ``0..n_way-1``."""
    feat_dim = features.size(1)
    protos = torch.zeros(
        n_way, feat_dim, device=features.device, dtype=features.dtype
    )
    for c in range(n_way):
        mask = labels == c
        if mask.any():
            protos[c] = F.normalize(features[mask].mean(dim=0), p=2, dim=0)
    return protos


def _compute_inv_std(cal_vars: Tensor) -> Tensor:
    """Compute normalized per-class inverse standard-deviation feature weights."""
    inv_std = 1.0 / torch.sqrt(cal_vars.clamp(min=0.0) + 1e-4)
    return inv_std / inv_std.mean(dim=1, keepdim=True).clamp(min=1e-6)


def _compute_similarity(
    query_z: Tensor,
    protos: Tensor,
    inv_std: Tensor | None = None,
) -> Tensor:
    """Compute standard or variance-weighted cosine similarity ``[N_q, n_way]``."""
    if inv_std is None:
        return query_z @ protos.t()
    return torch.einsum("qd,cd,cd->qc", query_z, protos, inv_std)


@torch.no_grad()
def compute_base_stats(
    model: nn.Module,
    dataloader: Any,
    device: torch.device,
    beta: float = 0.5,
    apply_tukey: bool = True,
) -> dict[str, Any]:
    """Extract base-class features and compute raw and calibrated class statistics.

    Args:
        model: Backbone network exposing ``extract_features(x)``.
        dataloader: Iterable yielding ``(images, labels)`` batches.
        device: Computation device for feature extraction.
        beta: Tukey power parameter.
        apply_tukey: Whether to apply ``tukey_transform`` before L2 normalization.

    Returns:
        Dictionary containing ``mean``, ``var``, ``raw_mean``, ``raw_var`` on CPU
        (each of shape ``[C, D]`` ordered by sorted class IDs ``0..C-1``) and ``beta``.
    """
    model.eval()
    all_feats: list[Tensor] = []
    all_labels: list[Tensor] = []

    for batch in dataloader:
        images, labels = batch[0], batch[1]
        feats = model.extract_features(images.to(device, non_blocking=True))
        all_feats.append(feats.float().cpu())
        all_labels.append(torch.as_tensor(labels, dtype=torch.long).cpu())

    raw_feats = torch.cat(all_feats, dim=0)
    labels_all = torch.cat(all_labels, dim=0)

    proc_feats = tukey_transform(raw_feats, beta=beta) if apply_tukey else raw_feats
    proc_feats = F.normalize(proc_feats, p=2, dim=1)

    unique_classes = torch.unique(labels_all, sorted=True)
    raw_means: list[Tensor] = []
    raw_vars: list[Tensor] = []
    cal_means: list[Tensor] = []
    cal_vars: list[Tensor] = []

    for cls_id in unique_classes:
        mask = labels_all == cls_id
        cls_raw = raw_feats[mask]
        cls_proc = proc_feats[mask]

        raw_means.append(cls_raw.mean(dim=0))
        raw_vars.append(cls_raw.var(dim=0, unbiased=False))
        cal_means.append(cls_proc.mean(dim=0))
        cal_vars.append(cls_proc.var(dim=0, unbiased=False))

    return {
        "mean": torch.stack(cal_means, dim=0),
        "var": torch.stack(cal_vars, dim=0),
        "raw_mean": torch.stack(raw_means, dim=0),
        "raw_var": torch.stack(raw_vars, dim=0),
        "beta": beta,
    }


def distribution_calibration(
    support_x: Tensor,
    support_y: Tensor,
    n_way: int,
    base_means: Tensor,
    base_vars: Tensor,
    top_k: int = 2,
    alpha: float = 0.21,
    beta: float = 0.5,
    use_tukey: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calibrate novel-class means and diagonal variances from base statistics.

    Returns:
        Tuple of ``(cal_means [n_way, D], cal_vars [n_way, D], z_s [N_s, D])``.
    """
    proc = tukey_transform(support_x, beta=beta) if use_tukey else support_x
    z_s = F.normalize(proc, p=2, dim=1)

    base_means_dev = base_means.to(device=z_s.device, dtype=z_s.dtype)
    base_vars_dev = base_vars.to(device=z_s.device, dtype=z_s.dtype)

    base_means_norm = F.normalize(base_means_dev, p=2, dim=1)
    sims = z_s @ base_means_norm.t()  # [N_s, C_base]

    k = min(top_k, base_means_dev.size(0))
    if k > 0:
        _, topk_idx = torch.topk(sims, k=k, dim=1, largest=True)
        sample_cal_means = (base_means_dev[topk_idx].sum(dim=1) + z_s) / (k + 1)
        sample_cal_vars = base_vars_dev[topk_idx].mean(dim=1) + alpha
    else:
        sample_cal_means = z_s
        sample_cal_vars = torch.full_like(z_s, fill_value=alpha)

    feat_dim = z_s.size(1)
    cal_means = torch.zeros(n_way, feat_dim, device=z_s.device, dtype=z_s.dtype)
    cal_vars = torch.zeros(n_way, feat_dim, device=z_s.device, dtype=z_s.dtype)

    for c in range(n_way):
        mask = support_y == c
        if mask.any():
            cal_means[c] = F.normalize(
                sample_cal_means[mask].mean(dim=0), p=2, dim=0
            )
            cal_vars[c] = sample_cal_vars[mask].mean(dim=0)

    return cal_means, cal_vars, z_s


def adaptive_prototype_update(
    init_prototypes: Tensor,
    support_z: Tensor,
    support_y: Tensor,
    query_z: Tensor,
    n_way: int,
    cal_vars: Tensor | None = None,
    num_iters: int = 3,
    temp: float = 10.0,
    momentum: float = 0.5,
    conf_power: float = 1.0,
) -> Tensor:
    """Iteratively refine class prototypes using confident query predictions."""
    protos = F.normalize(init_prototypes.clone(), p=2, dim=1)
    if num_iters <= 0:
        return protos

    feat_dim = support_z.size(1)
    support_sum = torch.zeros(
        n_way, feat_dim, device=support_z.device, dtype=support_z.dtype
    )
    support_cnt = torch.zeros(
        n_way, 1, device=support_z.device, dtype=support_z.dtype
    )
    for c in range(n_way):
        mask = support_y == c
        if mask.any():
            support_sum[c] = support_z[mask].sum(dim=0)
            support_cnt[c, 0] = float(mask.sum().item())

    inv_std = (
        _compute_inv_std(cal_vars.to(device=query_z.device, dtype=query_z.dtype))
        if cal_vars is not None
        else None
    )

    for _ in range(num_iters):
        sims = _compute_similarity(query_z, protos, inv_std=inv_std)
        probs = F.softmax(temp * sims, dim=1)
        weights = probs.pow(conf_power) if conf_power != 1.0 else probs

        q_sum = weights.t() @ query_z
        q_cnt = weights.sum(dim=0, keepdim=True).t()
        candidate = (support_sum + q_sum) / (support_cnt + q_cnt + 1e-6)
        candidate_norm = F.normalize(candidate, p=2, dim=1)
        protos = F.normalize(
            (1.0 - momentum) * protos + momentum * candidate_norm, p=2, dim=1
        )

    return protos


def predict_episode(
    support_feats: Tensor,
    support_y: Tensor,
    query_feats: Tensor,
    n_way: int,
    mode: str = "dc_apu",
    base_stats: dict[str, Any] | None = None,
    top_k: int = 2,
    alpha: float = 0.21,
    beta: float = 0.5,
    apu_iters: int = 3,
    apu_temp: float = 10.0,
    apu_momentum: float = 0.5,
    scale: float = 10.0,
) -> tuple[Tensor, dict[str, Any]]:
    """Run few-shot episode inference under the requested calibration mode.

    Supported modes: ``"proto_raw"``, ``"tukey_l2"``, ``"dc_only"``,
    ``"apu_only"``, and ``"dc_apu"``.
    """
    cal_vars: Tensor | None = None

    if mode == "proto_raw":
        s_z = F.normalize(support_feats, p=2, dim=1)
        q_z = F.normalize(query_feats, p=2, dim=1)
        protos = _compute_class_prototypes(s_z, support_y, n_way)
        logits = scale * _compute_similarity(q_z, protos)

    elif mode == "tukey_l2":
        s_z = F.normalize(tukey_transform(support_feats, beta=beta), p=2, dim=1)
        q_z = F.normalize(tukey_transform(query_feats, beta=beta), p=2, dim=1)
        protos = _compute_class_prototypes(s_z, support_y, n_way)
        logits = scale * _compute_similarity(q_z, protos)

    elif mode == "apu_only":
        s_z = F.normalize(tukey_transform(support_feats, beta=beta), p=2, dim=1)
        q_z = F.normalize(tukey_transform(query_feats, beta=beta), p=2, dim=1)
        init_protos = _compute_class_prototypes(s_z, support_y, n_way)
        protos = adaptive_prototype_update(
            init_prototypes=init_protos,
            support_z=s_z,
            support_y=support_y,
            query_z=q_z,
            n_way=n_way,
            cal_vars=None,
            num_iters=apu_iters,
            temp=apu_temp,
            momentum=apu_momentum,
        )
        logits = scale * _compute_similarity(q_z, protos)

    elif mode in ("dc_only", "dc_apu"):
        if base_stats is None:
            raise ValueError(f"base_stats is required when mode={mode!r}")

        base_means = base_stats["mean"].to(
            device=support_feats.device, dtype=support_feats.dtype
        )
        base_vars = base_stats["var"].to(
            device=support_feats.device, dtype=support_feats.dtype
        )
        cal_means, cal_vars, s_z = distribution_calibration(
            support_x=support_feats,
            support_y=support_y,
            n_way=n_way,
            base_means=base_means,
            base_vars=base_vars,
            top_k=top_k,
            alpha=alpha,
            beta=beta,
            use_tukey=True,
        )
        q_z = F.normalize(tukey_transform(query_feats, beta=beta), p=2, dim=1)

        if mode == "dc_only":
            protos = cal_means
        else:
            protos = adaptive_prototype_update(
                init_prototypes=cal_means,
                support_z=s_z,
                support_y=support_y,
                query_z=q_z,
                n_way=n_way,
                cal_vars=cal_vars,
                num_iters=apu_iters,
                temp=apu_temp,
                momentum=apu_momentum,
            )

        inv_std = _compute_inv_std(cal_vars)
        logits = scale * _compute_similarity(q_z, protos, inv_std=inv_std)

    else:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of "
            "'proto_raw', 'tukey_l2', 'dc_only', 'apu_only', 'dc_apu'."
        )

    info = {
        "prototypes": protos,
        "support_proc": s_z,
        "query_proc": q_z,
        "cal_vars": cal_vars,
    }
    return logits, info


__all__ = [
    "tukey_transform",
    "compute_base_stats",
    "distribution_calibration",
    "adaptive_prototype_update",
    "predict_episode",
]
