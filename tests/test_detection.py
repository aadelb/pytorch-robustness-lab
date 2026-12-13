"""Unit tests for spectral-signature backdoor detection."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.detection import (
    detection_report,
    flag_top_k,
    penultimate_activations,
    per_class_spectral_flags,
    spectral_signature_scores,
)
from pytorch_robustness_lab.model import SmallCNN


def _two_cluster_activations(
    n_clean: int = 200, n_poison: int = 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean activations plus poisoned ones offset along one axis."""
    generator = torch.Generator().manual_seed(0)
    clean = torch.randn(n_clean, 16, generator=generator)
    poison = torch.randn(n_poison, 16, generator=generator) + 8.0
    activations = torch.cat([clean, poison])
    clean_mask = torch.zeros(n_clean, dtype=torch.bool)
    poison_mask = torch.cat([clean_mask, torch.ones(n_poison, dtype=torch.bool)])
    return activations, poison_mask


def test_spectral_scores_flag_separated_cluster() -> None:
    activations, poison_mask = _two_cluster_activations()
    scores = spectral_signature_scores(activations)
    assert scores.shape == (activations.shape[0],)
    flagged = flag_top_k(scores, int(poison_mask.sum()))
    report = detection_report(poison_mask, flagged)
    assert report["precision"] == pytest.approx(1.0)
    assert report["recall"] == pytest.approx(1.0)


def test_per_class_flags_find_poisons_hidden_by_class_means() -> None:
    """Poisons relabelled into class 0: pooled scores miss them, per-class finds them."""
    generator = torch.Generator().manual_seed(1)
    n_per_class = 200
    # Two well-separated classes; the trigger offset is small relative to the
    # class separation, so it is invisible in the pooled covariance.
    class_offset = 40.0
    trigger_offset = 6.0
    class0 = torch.randn(n_per_class, 16, generator=generator) + class_offset
    class1 = torch.randn(n_per_class, 16, generator=generator) - class_offset
    n_poison = 20
    poison = (
        torch.randn(n_poison, 16, generator=generator)
        + class_offset
        + trigger_offset * torch.tensor([0.0, 1.0] + [0.0] * 14)
    )
    activations = torch.cat([class0, class1, poison])
    labels = torch.cat(
        [torch.zeros(n_per_class), torch.ones(n_per_class), torch.zeros(n_poison)]
    ).long()
    poison_mask = torch.cat(
        [torch.zeros(2 * n_per_class, dtype=torch.bool), torch.ones(n_poison, dtype=torch.bool)]
    )

    # Pooled (all-class) scores are dominated by the class-mean direction.
    pooled = flag_top_k(spectral_signature_scores(activations), 2 * n_poison)
    pooled_report = detection_report(poison_mask, pooled)
    assert pooled_report["recall"] < 0.5

    # Per-class centring removes the class means and exposes the trigger.
    # Precision is capped near 0.5 by construction: every class is over-flagged
    # at 2x the expected poison rate, but only one class actually carries poison.
    flagged = per_class_spectral_flags(
        activations, labels, flag_fraction=2 * n_poison / activations.shape[0]
    )
    report = detection_report(poison_mask, flagged)
    assert report["recall"] >= 0.9
    assert report["precision"] >= 0.35


def test_spectral_scores_survive_rank_deficient_covariance() -> None:
    """Few samples in 128 dims: covariance is near rank-1; eigh must not fail."""
    activations = torch.randn(3, 128, generator=torch.Generator().manual_seed(2))
    activations = activations[0:1].expand(3, -1) + 0.001 * torch.randn(3, 128)
    scores = spectral_signature_scores(activations)
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()


def test_per_class_flags_validate_fraction() -> None:
    activations = torch.randn(6, 4)
    labels = torch.zeros(6, dtype=torch.long)
    with pytest.raises(ValueError, match="flag_fraction"):
        per_class_spectral_flags(activations, labels, 1.5)


def test_flag_top_k_boundaries() -> None:
    scores = torch.tensor([0.1, 0.9, 0.5, 0.7])
    assert flag_top_k(scores, 0).sum() == 0
    assert flag_top_k(scores, 99).all()
    top_two = flag_top_k(scores, 2)
    assert top_two.tolist() == [False, True, False, True]


def test_flag_top_k_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        flag_top_k(torch.ones(5), -1)


def test_detection_report_hand_computed() -> None:
    poison_mask = torch.tensor([True, True, False, False])
    flagged = torch.tensor([True, False, True, False])
    report = detection_report(poison_mask, flagged)
    assert report["precision"] == pytest.approx(0.5)
    assert report["recall"] == pytest.approx(0.5)
    assert report["flagged_count"] == 2.0
    assert report["poisoned_count"] == 2.0


def test_detection_report_empty_edge_cases() -> None:
    poison_mask = torch.zeros(4, dtype=torch.bool)
    flagged = torch.zeros(4, dtype=torch.bool)
    report = detection_report(poison_mask, flagged)
    assert report["precision"] == 0.0
    assert report["recall"] == 0.0


def test_penultimate_activations_shape_and_detached() -> None:
    torch.manual_seed(0)
    model = SmallCNN()
    dataset = TensorDataset(torch.rand(6, 1, 28, 28), torch.zeros(6, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=4)
    activations = penultimate_activations(model, loader, torch.device("cpu"))
    assert activations.shape == (6, 128)
    assert not activations.requires_grad


def test_penultimate_activations_empty_loader_raises() -> None:
    model = SmallCNN()
    empty = DataLoader(TensorDataset(torch.empty(0, 1, 28, 28), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        penultimate_activations(model, empty, torch.device("cpu"))
