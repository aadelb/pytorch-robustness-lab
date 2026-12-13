"""Unit tests for spectral-signature backdoor detection."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.detection import (
    detection_report,
    flag_top_k,
    penultimate_activations,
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
