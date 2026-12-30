"""Few-shot learning methods: calibration, APU, and FOMAML."""

from .calibration import (
    adaptive_prototype_update,
    compute_base_stats,
    distribution_calibration,
    predict_episode,
    tukey_transform,
)
from .maml import FOMAML

__all__ = [
    "tukey_transform",
    "compute_base_stats",
    "distribution_calibration",
    "adaptive_prototype_update",
    "predict_episode",
    "FOMAML",
]
