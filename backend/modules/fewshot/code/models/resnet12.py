"""ResNet-12 backbone with DropBlock2D, FeatureCalibrationUnit, and CosineClassifier."""

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropBlock2D(nn.Module):
    """Standard 2D DropBlock regularization active only during training."""

    def __init__(self, drop_prob: float = 0.1, block_size: int = 5):
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x

        b, c, h, w = x.shape
        bs = min(self.block_size, h, w)
        if bs <= 1:
            return F.dropout(x, p=min(self.drop_prob, 1.0), training=True)

        valid_h = h - bs + 1
        valid_w = w - bs + 1
        gamma = (
            self.drop_prob
            / (bs * bs)
            * (h * w)
            / (valid_h * valid_w)
        )
        gamma = max(0.0, min(gamma, 1.0))

        mask_centers = torch.bernoulli(
            torch.full((b, c, valid_h, valid_w), gamma, device=x.device, dtype=torch.float32)
        )
        pad = bs - 1
        padded = F.pad(mask_centers, (pad, pad, pad, pad), mode="constant", value=0.0)
        block_mask = 1.0 - F.max_pool2d(padded, kernel_size=bs, stride=1, padding=0)
        block_mask = block_mask.to(dtype=x.dtype)

        elems_per_sample = float(c * h * w)
        kept = block_mask.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0)
        scale = elems_per_sample / kept
        return x * block_mask * scale


class FeatureCalibrationUnit(nn.Module):
    """Lightweight learnable feature distribution calibration unit applied after GAP.

    Applies LayerNorm + learnable channel scale/shift with residual gating:
    ``x + gate * (gamma * LayerNorm(x) + beta)``.
    """

    def __init__(self, dim: int = 640):
        super().__init__()
        self.dim = int(dim)
        self.norm = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.gamma = nn.Parameter(torch.ones(self.dim))
        self.beta = nn.Parameter(torch.zeros(self.dim))
        self.gate = nn.Parameter(torch.full((self.dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_affine = self.norm(x) * self.gamma + self.beta
        return x + self.gate * norm_affine


class CosineClassifier(nn.Module):
    """Cosine similarity classifier with learnable scalar temperature."""

    def __init__(self, in_dim: int = 640, num_classes: int = 64, scale_init: float = 10.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.weight = nn.Parameter(torch.empty(self.num_classes, self.in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(x_norm, w_norm)


class _BasicBlock(nn.Module):
    """Three-conv residual block used in ResNet-12."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        drop_rate: float = 0.0,
        dropblock_size: int = 5,
        use_dropblock: bool = False,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.leaky_relu = nn.LeakyReLU(0.1, inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None

        self.dropblock = (
            DropBlock2D(drop_prob=drop_rate, block_size=dropblock_size)
            if use_dropblock
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)

        out = self.leaky_relu(self.bn1(self.conv1(x)))
        out = self.leaky_relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        out = self.leaky_relu(out + identity)
        out = self.maxpool(out)
        if self.dropblock is not None:
            out = self.dropblock(out)
        return out


class ResNet12(nn.Module):
    """ResNet-12 backbone for few-shot classification with optional FeatureCalibrationUnit."""

    def __init__(
        self,
        num_classes: int = 64,
        use_cal_unit: bool = True,
        drop_rate: float = 0.1,
        dropblock_size: int = 5,
        channels: Tuple[int, int, int, int] = (64, 160, 320, 640),
    ):
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 channel stages for ResNet12, got {channels}")

        self.channels = tuple(channels)
        self.feat_dim = self.channels[-1]
        self.use_cal_unit = bool(use_cal_unit)

        self.layer1 = _BasicBlock(
            3, self.channels[0], drop_rate=drop_rate, dropblock_size=dropblock_size, use_dropblock=False
        )
        self.layer2 = _BasicBlock(
            self.channels[0], self.channels[1], drop_rate=drop_rate, dropblock_size=dropblock_size, use_dropblock=False
        )
        self.layer3 = _BasicBlock(
            self.channels[1], self.channels[2], drop_rate=drop_rate, dropblock_size=dropblock_size, use_dropblock=True
        )
        self.layer4 = _BasicBlock(
            self.channels[2], self.channels[3], drop_rate=drop_rate, dropblock_size=dropblock_size, use_dropblock=True
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.cal_unit = FeatureCalibrationUnit(self.feat_dim) if self.use_cal_unit else None
        self.classifier = CosineClassifier(in_dim=self.feat_dim, num_classes=num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [B, feat_dim] embeddings after GAP and optional calibration unit."""
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        feat = torch.flatten(x, 1)
        if self.cal_unit is not None:
            feat = self.cal_unit(feat)
        return feat

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat = self.extract_features(x)
        logits = self.classifier(feat)
        if return_features:
            return logits, feat
        return logits
