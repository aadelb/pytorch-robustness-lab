"""The small CNN used in every experiment: two conv + two fc layers.

No dropout and no batch normalisation: every layer is deterministic and the
network's gradients with respect to the input are well defined, which keeps
both attacks and seeded runs reproducible.
"""

from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    """A compact classifier for 28x28 (MNIST) or 32x32 (CIFAR-10) images."""

    def __init__(
        self,
        in_channels: int = 1,
        side: int = 28,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if side % 4 != 0:
            msg = f"side must be divisible by 4 (got {side})"
            raise ValueError(msg)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        pooled = side // 4
        self.fc1 = nn.Linear(64 * pooled * pooled, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate activations (the 128-d input of ``fc2``)."""
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        return torch.relu(self.fc1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        logits: torch.Tensor = self.fc2(features)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters, for reporting in results JSON."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
