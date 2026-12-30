"""Baseline ResNet-18 backbone adapted for 84x84 mini-ImageNet inputs."""

from typing import Tuple, Union

import torch
import torch.nn as nn
from torchvision.models import resnet18


class BaselineResNet18(nn.Module):
    """Standard ResNet-18 with 3x3 stem and no initial maxpool for 84x84 images."""

    def __init__(self, num_classes: int = 64):
        super().__init__()
        self.feat_dim = 512
        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Linear(self.feat_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [B, 512] global-average-pooled features."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat = self.extract_features(x)
        logits = self.backbone.fc(feat)
        if return_features:
            return logits, feat
        return logits
