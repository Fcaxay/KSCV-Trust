"""First-Order Model-Agnostic Meta-Learning (FOMAML) baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FOMAML(nn.Module):
    """First-Order MAML wrapper around a feature-extracting backbone.

    Uses ``torch.func.functional_call`` with cloned parameters and buffers so
    inner-loop adaptation never mutates the base network's BatchNorm statistics.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int,
        n_way: int = 5,
        inner_lr: float = 0.01,
        inner_steps: int = 5,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(feat_dim, n_way)
        self.n_way = n_way
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps

    def forward(self, x: Tensor) -> Tensor:
        """Compute classification logits from backbone features."""
        features = self.backbone.extract_features(x)
        return self.classifier(features)

    def forward_functional(
        self,
        x: Tensor,
        params: dict[str, Tensor],
        buffers: dict[str, Tensor],
    ) -> Tensor:
        """Run a functional forward pass with supplied parameters and buffers."""
        return torch.func.functional_call(self, {**params, **buffers}, (x,))

    def adapt_and_eval(
        self,
        support_x: Tensor,
        support_y: Tensor,
        query_x: Tensor,
        query_y: Tensor,
        train_mode: bool = True,
    ) -> tuple[Tensor, float, dict[str, Tensor] | None]:
        """Adapt on an episode's support set and evaluate on its query set.

        Returns:
            Tuple of ``(loss_q.detach(), acc_q_pct, first_order_grads_or_none)``.
        """
        fast_weights = {
            name: param.detach().clone().requires_grad_(True)
            for name, param in self.named_parameters()
        }
        fast_buffers = {
            name: buf.clone() for name, buf in self.named_buffers()
        }

        # Always enable grad for inner-loop SGD even when called under torch.no_grad().
        with torch.enable_grad():
            for _ in range(self.inner_steps):
                logits_s = self.forward_functional(
                    support_x, fast_weights, fast_buffers
                )
                loss_s = F.cross_entropy(logits_s, support_y)
                grads_s = torch.autograd.grad(
                    loss_s,
                    tuple(fast_weights.values()),
                    create_graph=False,
                    allow_unused=True,
                )
                fast_weights = {
                    name: (w - self.inner_lr * g) if g is not None else w
                    for (name, w), g in zip(fast_weights.items(), grads_s)
                }

        if train_mode:
            with torch.enable_grad():
                logits_q = self.forward_functional(
                    query_x, fast_weights, fast_buffers
                )
                loss_q = F.cross_entropy(logits_q, query_y)
                grads_q = torch.autograd.grad(
                    loss_q,
                    tuple(fast_weights.values()),
                    create_graph=False,
                    allow_unused=True,
                )
                grad_dict = {
                    name: g.detach() if g is not None else torch.zeros_like(w)
                    for (name, w), g in zip(fast_weights.items(), grads_q)
                }
        else:
            with torch.no_grad():
                logits_q = self.forward_functional(
                    query_x, fast_weights, fast_buffers
                )
                loss_q = F.cross_entropy(logits_q, query_y)
                grad_dict = None

        with torch.no_grad():
            preds_q = logits_q.argmax(dim=1)
            acc_q = float((preds_q == query_y).float().mean().item() * 100.0)

        return loss_q.detach(), acc_q, grad_dict


__all__ = ["FOMAML"]
