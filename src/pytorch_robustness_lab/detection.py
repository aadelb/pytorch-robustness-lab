"""Backdoor detection on the penultimate layer via spectral signatures.

Implements the method of Tran et al. (2018): centre the penultimate
activations, take the top eigenvector of their covariance and score each
sample by the magnitude of its projection. Poisoned points tend to sit in a
direction of their own because they share the trigger, so they concentrate
at the top of the score ranking.
"""

from __future__ import annotations

import torch

from pytorch_robustness_lab.data import BatchLoader
from pytorch_robustness_lab.model import SmallCNN


def penultimate_activations(
    model: SmallCNN, loader: BatchLoader, device: torch.device
) -> torch.Tensor:
    """Stack penultimate activations for a whole loader: shape ``(n, 128)``."""
    model.to(device)
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for images, _labels in loader:
            features = model.forward_features(images.to(device))
            chunks.append(features.cpu())
    if not chunks:
        msg = "activation loader is empty"
        raise ValueError(msg)
    return torch.cat(chunks)


def spectral_signature_scores(activations: torch.Tensor) -> torch.Tensor:
    """Outlier score per sample: |projection on the top covariance eigenvector|."""
    centred = activations - activations.mean(dim=0, keepdim=True)
    n = centred.shape[0]
    covariance = centred.T @ centred / n
    _eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    top_direction: torch.Tensor = eigenvectors[:, -1]
    scores: torch.Tensor = (centred @ top_direction).abs()
    return scores


def flag_top_k(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask marking the ``k`` highest-scoring samples."""
    if k < 0:
        msg = f"k must be non-negative, got {k}"
        raise ValueError(msg)
    k = min(k, scores.numel())
    mask = torch.zeros(scores.numel(), dtype=torch.bool)
    if k == 0:
        return mask
    threshold = torch.topk(scores, k).values[-1]
    mask[scores >= threshold] = True
    return mask


def detection_report(poison_mask: torch.Tensor, flagged: torch.Tensor) -> dict[str, float]:
    """Precision/recall of flagged samples against the ground-truth mask."""
    true_positives = int((flagged & poison_mask).sum())
    flagged_count = int(flagged.sum())
    poisoned_count = int(poison_mask.sum())
    precision = true_positives / flagged_count if flagged_count else 0.0
    recall = true_positives / poisoned_count if poisoned_count else 0.0
    return {
        "flagged_count": float(flagged_count),
        "poisoned_count": float(poisoned_count),
        "precision": precision,
        "recall": recall,
    }
