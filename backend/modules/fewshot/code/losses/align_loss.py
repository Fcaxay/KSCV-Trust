"""Distribution alignment loss combining smoothed CE, intra-class compactness, and inter-class margin."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionAlignmentLoss(nn.Module):
    """Joint cross-entropy + hyperspherical intra/inter-class distribution alignment loss."""

    def __init__(
        self,
        lambda_align: float = 0.2,
        intra_weight: float = 1.0,
        inter_weight: float = 0.5,
        margin: float = 0.2,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.lambda_align = float(lambda_align)
        self.intra_weight = float(intra_weight)
        self.inter_weight = float(inter_weight)
        self.margin = float(margin)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ce_loss = F.cross_entropy(
            logits.float(), targets, label_smoothing=self.label_smoothing
        )

        z = F.normalize(features.float(), p=2, dim=1)
        unique_labels = torch.unique(targets)

        intra_losses = []
        centroids = []
        for lbl in unique_labels:
            z_c = z[targets == lbl]
            centroid = z_c.mean(dim=0)
            centroids.append(centroid)
            if z_c.size(0) >= 2:
                dist_sq = (z_c - centroid.unsqueeze(0)).pow(2).sum(dim=1).mean()
                intra_losses.append(dist_sq)

        if intra_losses:
            l_intra = torch.stack(intra_losses).mean()
        else:
            l_intra = z.new_zeros(())

        if len(centroids) >= 2:
            c_mat = F.normalize(torch.stack(centroids, dim=0), p=2, dim=1)
            sim_mat = c_mat @ c_mat.t()
            k = c_mat.size(0)
            off_diag_mask = ~torch.eye(k, dtype=torch.bool, device=z.device)
            off_diag_sims = sim_mat[off_diag_mask]
            l_inter = (F.relu(off_diag_sims - self.margin) ** 2).mean()
        else:
            l_inter = z.new_zeros(())

        align_loss = self.intra_weight * l_intra + self.inter_weight * l_inter
        total_loss = ce_loss + self.lambda_align * align_loss
        return total_loss, ce_loss, align_loss
