import json
import os
import random
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    """Resolve compute device from string ('auto', 'cuda', 'mps', 'cpu', etc.)."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def ensure_dir(path: str) -> str:
    """Create directory if it does not exist and return the path."""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def count_parameters(model: nn.Module, trainable_only: bool = False) -> float:
    """Return model parameter count in millions (e.g., 12.42).

    Args:
        model: PyTorch module to inspect.
        trainable_only: If True, count only parameters with requires_grad=True.
            Defaults to False (total parameters).
    """
    if trainable_only:
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        total = sum(p.numel() for p in model.parameters())
    return float(total / 1e6)


def compute_confidence_interval(accuracies: Iterable[float]) -> tuple[float, float]:
    """Compute mean accuracy and 95% confidence interval half-width.

    Args:
        accuracies: Sequence of accuracy values standardized as percentage floats
            in [0, 100] (e.g., 82.5 for 82.5%).

    Returns:
        Tuple (mean_pct, ci95_pct) in [0, 100], where
        ci95_pct = 1.96 * std / sqrt(n). Returns (0.0, 0.0) if empty.
    """
    arr = np.asarray(list(accuracies), dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0
    mean_pct = float(np.mean(arr))
    if n == 1:
        return mean_pct, 0.0
    std_pct = float(np.std(arr, ddof=1))
    ci95_pct = float(1.96 * std_pct / np.sqrt(n))
    return mean_pct, ci95_pct


def save_json(data: dict, path: str) -> None:
    """Serialize dictionary to a UTF-8 JSON file with indentation."""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> dict:
    """Load a dictionary from a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(state: dict, path: str) -> None:
    """Save a PyTorch checkpoint dictionary, ensuring parent directory exists."""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    torch.save(state, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    """Load a PyTorch checkpoint dictionary safely across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class AverageMeter:
    """Tracks the current value, running sum, count, and average of a metric."""

    def __init__(self) -> None:
        self.val: float = 0.0
        self.avg: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += int(n)
        self.avg = self.sum / self.count if self.count > 0 else 0.0
