"""Data-integrity experiment primitives: trigger stamping and relabelling.

A backdoor is planted by stamping a small white patch on a fraction of
training images and relabelling them to an attacker-chosen target class.
Stamping is surgical: it touches exactly ``patch_size ** 2`` pixels per
image and leaves every other pixel bit-identical.
"""

from __future__ import annotations

import torch

from pytorch_robustness_lab.data import BatchLoader
from pytorch_robustness_lab.model import SmallCNN


def default_patch_position(side: int, patch_size: int) -> tuple[int, int]:
    """Bottom-right corner of the image, the conventional trigger location."""
    if patch_size > side:
        msg = f"patch_size {patch_size} exceeds image side {side}"
        raise ValueError(msg)
    return side - patch_size, side - patch_size


def stamp_patch(
    x: torch.Tensor,
    position: tuple[int, int],
    patch_size: int = 3,
    value: float = 1.0,
) -> torch.Tensor:
    """Return a copy of ``x`` (..., C, H, W) with a square patch stamped.

    Only the ``patch_size ** 2`` pixels per channel inside the square change;
    every other value is untouched.
    """
    row, col = position
    patched = x.clone()
    patched[..., row : row + patch_size, col : col + patch_size] = value
    return patched


def poison_training_set(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    fraction: float,
    target_class: int,
    patch_size: int,
    position: tuple[int, int],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stamp and relabel a random ``round(fraction * n)`` subset of samples.

    Returns the poisoned images, poisoned labels and a boolean mask that is
    True exactly for the poisoned indices (ground truth for detection).
    """
    if not 0.0 <= fraction <= 1.0:
        msg = f"fraction must be in [0, 1], got {fraction}"
        raise ValueError(msg)
    n = images.shape[0]
    k = round(fraction * n)
    order = torch.randperm(n, generator=generator)
    chosen = order[:k]

    poisoned_images = images.clone()
    poisoned_images[chosen] = stamp_patch(images[chosen], position, patch_size)
    poisoned_labels = labels.clone()
    poisoned_labels[chosen] = target_class
    mask = torch.zeros(n, dtype=torch.bool)
    mask[chosen] = True
    return poisoned_images, poisoned_labels, mask


def trigger_success_rate(
    model: SmallCNN,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    target_class: int,
    patch_size: int,
    position: tuple[int, int],
    device: torch.device,
) -> float:
    """Fraction of patched test images (true label != target) predicted as target."""
    eligible = labels != target_class
    if int(eligible.sum()) == 0:
        msg = "no test sample has a label different from the target class"
        raise ValueError(msg)
    patched = stamp_patch(images[eligible], position, patch_size).to(device)
    model.eval()
    with torch.no_grad():
        predictions = model(patched).argmax(dim=1).cpu()
    return float((predictions == target_class).float().mean())


def materialise_loader(loader: BatchLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate a non-shuffling loader into full ``(images, labels)`` tensors."""
    batches = list(loader)
    if not batches:
        msg = "loader is empty"
        raise ValueError(msg)
    images = torch.cat([images for images, _ in batches])
    labels = torch.cat([labels for _, labels in batches])
    return images, labels
