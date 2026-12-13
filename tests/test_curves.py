"""Unit tests for accuracy-versus-epsilon curves."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.config import AttackConfig
from pytorch_robustness_lab.curves import CurvePoint, epsilon_curve, max_eps_index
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


def test_max_eps_index_handles_unsorted_grids() -> None:
    """Regression: `*_at_max_eps` scalars must follow the largest epsilon,
    not whichever epsilon happens to be last in the argument list."""
    assert max_eps_index((0.1, 0.3, 0.05)) == 1
    assert max_eps_index((0.0, 0.1)) == 1
    assert max_eps_index((0.15,)) == 0
    with pytest.raises(ValueError, match="non-empty"):
        max_eps_index(())


def test_epsilon_curve_is_independent_of_rng_position() -> None:
    """Regression: a seeded sweep must not depend on how much randomness
    earlier steps of an experiment consumed (PGD random starts)."""
    torch.manual_seed(0)
    model = SmallCNN().eval()
    loader = _loader()
    attack = AttackConfig(eps=0.3, steps=2)
    first = epsilon_curve(model, loader, torch.device("cpu"), attack, (0.3,), seed=11)
    torch.rand(5000)  # advance the global RNG between the two sweeps
    second = epsilon_curve(model, loader, torch.device("cpu"), attack, (0.3,), seed=11)
    assert first == second
