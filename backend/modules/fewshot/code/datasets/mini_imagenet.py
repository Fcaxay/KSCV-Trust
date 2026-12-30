import os
from typing import Iterator, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(split: str = "train", image_size: int = 84) -> transforms.Compose:
    """Return torchvision transform pipeline for mini-ImageNet splits."""
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if split == "train":
        ops = []
        if image_size != 84:
            ops.append(transforms.Resize((image_size, image_size)))
        ops.extend(
            [
                transforms.RandomCrop(image_size, padding=8),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
        return transforms.Compose(ops)

    if split in ("val", "test"):
        ops = []
        if image_size != 84:
            ops.append(transforms.Resize((image_size, image_size)))
        ops.extend([transforms.ToTensor(), normalize])
        return transforms.Compose(ops)

    raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")


class MiniImageNetDataset(Dataset):
    """Dataset backed by pre-generated mini_imagenet_{split}.npz files."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        npz_path = os.path.join(data_dir, f"mini_imagenet_{split}.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f"Dataset file not found: {npz_path}. Run prepare_data.py first."
            )

        with np.load(npz_path) as data:
            self.images: np.ndarray = data["images"].astype(np.uint8)
            self.labels: np.ndarray = data["labels"].astype(np.int64)

        self.split = split
        self.transform = transform
        self.num_classes: int = (
            int(len(np.unique(self.labels))) if len(self.labels) > 0 else 0
        )

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img_tensor = self.transform(img)
        else:
            img_tensor = transforms.ToTensor()(img)
        return img_tensor, int(self.labels[idx])


class CategoriesSampler:
    """Episodic batch sampler yielding indices in STRICT SHOT-MAJOR order:

    [c0_s0, c1_s0, ..., c{W-1}_s0, c0_s1, c1_s1, ..., c{W-1}_s{n_per-1}]
    """

    def __init__(
        self,
        labels,
        n_batch: int,
        n_way: int,
        n_per: int,
        seed: Optional[int] = None,
    ) -> None:
        labels_arr = np.asarray(labels, dtype=np.int64)
        unique_classes = np.sort(np.unique(labels_arr))
        self.m_ind = [np.where(labels_arr == c)[0] for c in unique_classes]

        if len(self.m_ind) < n_way:
            raise ValueError(
                f"n_way ({n_way}) exceeds available classes ({len(self.m_ind)})."
            )

        self.n_batch = int(n_batch)
        self.n_way = int(n_way)
        self.n_per = int(n_per)
        self.seed = seed

    def __len__(self) -> int:
        return self.n_batch

    def __iter__(self) -> Iterator[list[int]]:
        rng = (
            np.random.default_rng(self.seed)
            if self.seed is not None
            else np.random
        )
        num_classes = len(self.m_ind)
        for _ in range(self.n_batch):
            chosen_classes = rng.choice(num_classes, size=self.n_way, replace=False)
            per_class_picks = []
            for cls_idx in chosen_classes:
                pool = self.m_ind[int(cls_idx)]
                replace = len(pool) < self.n_per
                picks = rng.choice(pool, size=self.n_per, replace=replace)
                per_class_picks.append(picks)

            # Shape [n_way, n_per] -> transpose [n_per, n_way] -> shot-major flatten
            grid = np.stack(per_class_picks, axis=0)
            batch = grid.T.reshape(-1).tolist()
            yield [int(i) for i in batch]


def split_episode(
    images: torch.Tensor,
    n_way: int,
    k_shot: int,
    q_query: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a shot-major episode tensor into support and query sets.

    Args:
        images: Tensor of shape [n_way * (k_shot + q_query), ...].
        n_way: Number of classes in the episode.
        k_shot: Number of support samples per class.
        q_query: Number of query samples per class.

    Returns:
        (support_x, support_y, query_x, query_y)
    """
    expected = n_way * (k_shot + q_query)
    if images.size(0) != expected:
        raise ValueError(
            f"Expected {expected} episode samples (n_way={n_way}, k_shot={k_shot}, "
            f"q_query={q_query}), but got {images.size(0)}."
        )

    n_support = n_way * k_shot
    support_x = images[:n_support]
    query_x = images[n_support:]
    support_y = torch.arange(n_way, device=images.device, dtype=torch.long).repeat(
        k_shot
    )
    query_y = torch.arange(n_way, device=images.device, dtype=torch.long).repeat(
        q_query
    )
    return support_x, support_y, query_x, query_y
