"""Unit tests for the small CNN."""

from __future__ import annotations

import pytest
import torch

from pytorch_robustness_lab.model import SmallCNN, count_parameters


@pytest.mark.parametrize("in_channels,side", [(1, 28), (3, 32)])
def test_forward_shapes(in_channels: int, side: int) -> None:
    torch.manual_seed(0)
    model = SmallCNN(in_channels=in_channels, side=side, num_classes=10)
    x = torch.rand(4, in_channels, side, side)
    logits = model(x)
    features = model.forward_features(x)
    assert logits.shape == (4, 10)
    assert features.shape == (4, 128)


def test_invalid_side_raises() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        SmallCNN(in_channels=1, side=30, num_classes=10)


def test_same_seed_same_initialisation() -> None:
    torch.manual_seed(7)
    first = SmallCNN()
    torch.manual_seed(7)
    second = SmallCNN()
    for p1, p2 in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_count_parameters_positive() -> None:
    model = SmallCNN()
    assert count_parameters(model) > 0


def test_forward_has_no_stochastic_layers() -> None:
    """No dropout/BN: repeated eval forwards must be identical."""
    torch.manual_seed(0)
    model = SmallCNN().eval()
    x = torch.rand(2, 1, 28, 28)
    assert torch.equal(model(x), model(x))
