"""Backdoor detection on the penultimate layer via spectral signatures.

Implements the method of Tran et al. (2018). The crucial detail is that
signatures are computed **within each class**: poisoned samples are
relabelled into one target class, so once class means are removed the
triggered images sit in a direction of their own in that class's centred
activation covariance. Scoring every sample by the magnitude of its
projection on the top within-class eigenvector ranks the poisoned points at
the top; the detector flags ``2 x expected poison count`` samples.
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
    # Tiny diagonal regularisation: with few samples per class in a 128-d
    # space the covariance is rank-deficient and raw eigh can fail to converge.
    covariance = covariance + 1e-6 * torch.eye(
        covariance.shape[0], dtype=covariance.dtype, device=covariance.device
    )
    _eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    top_direction: torch.Tensor = eigenvectors[:, -1]
    scores: torch.Tensor = (centred @ top_direction).abs()
    return scores


def per_class_spectral_flags(
    activations: torch.Tensor, labels: torch.Tensor, flag_fraction: float
) -> torch.Tensor:
    """Flag the top ``flag_fraction`` of each class by spectral score.

    ``flag_fraction`` is typically ``2 * poison_fraction`` (twice the
    expected poisoned share, per Tran et al.), applied to every class since
    the defender does not know which class carries the trigger.
    """
    if not 0.0 <= flag_fraction <= 1.0:
        msg = f"flag_fraction must be in [0, 1], got {flag_fraction}"
        raise ValueError(msg)
    flagged = torch.zeros(activations.shape[0], dtype=torch.bool)
    for class_id in torch.unique(labels):
        in_class = labels == class_id
        scores = spectral_signature_scores(activations[in_class])
        k = round(flag_fraction * int(in_class.sum()))
        flagged[in_class] = flag_top_k(scores, k)
    return flagged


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
