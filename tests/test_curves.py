"""Unit tests for accuracy-versus-epsilon curves."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.config import AttackConfig
from pytorch_robustness_lab.curves import CurvePoint, epsilon_curve
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.train import evaluate_accuracy


def _loader(n: int = 16, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.rand(n, 1, 28, 28, generator=generator),
        torch.randint(0, 10, (n,), generator=generator),
    )
    return DataLoader(dataset, batch_size=8)


def test_epsilon_curve_matches_clean_accuracy_at_zero() -> None:
    torch.manual_seed(0)
    model = SmallCNN().eval()
    loader = _loader()
    points = epsilon_curve(
        model, loader, torch.device("cpu"), AttackConfig(eps=0.1, steps=2), (0.0, 0.1)
    )
    assert [point.eps for point in points] == [0.0, 0.1]
    assert points[0].accuracy == pytest.approx(
        evaluate_accuracy(model, loader, torch.device("cpu"))
    )


def test_epsilon_curve_accuracy_stays_in_range_and_drops_or_holds() -> None:
    torch.manual_seed(1)
    model = SmallCNN().eval()
    points = epsilon_curve(
        model, _loader(), torch.device("cpu"), AttackConfig(eps=0.3, steps=3), (0.0, 0.3)
    )
    for point in points:
        assert 0.0 <= point.accuracy <= 1.0
    assert points[1].accuracy <= points[0].accuracy


def test_curve_point_is_plain_data() -> None:
    point = CurvePoint(eps=0.1, accuracy=0.5)
    assert (point.eps, point.accuracy) == (0.1, 0.5)
