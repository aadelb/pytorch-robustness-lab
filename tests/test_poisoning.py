"""Unit tests for trigger stamping, poisoning and trigger success rate."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.poisoning import (
    default_patch_position,
    materialise_loader,
    poison_training_set,
    stamp_patch,
    trigger_success_rate,
)


class _ConstantPredictor(nn.Module):
    """Predicts one fixed class for every input."""

    def __init__(self, predicted_class: int, num_classes: int = 10) -> None:
        super().__init__()
        self.logits = torch.zeros(num_classes)
        self.logits[predicted_class] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        return self.logits.expand(batch, -1)


def test_stamp_patch_touches_exactly_patch_pixels() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(4, 1, 28, 28, generator=generator)
    position = (25, 25)
    patched = stamp_patch(x, position, patch_size=3, value=1.0)
    changed = patched != x
    assert changed.sum() == 4 * 9  # 9 pixels per image
    assert torch.all(patched[..., 25:28, 25:28] == 1.0)
    untouched = patched.clone()
    untouched[..., 25:28, 25:28] = x[..., 25:28, 25:28]
    assert torch.equal(untouched, x)


def test_stamp_patch_leaves_original_untouched() -> None:
    x = torch.rand(2, 1, 28, 28)
    original = x.clone()
    stamp_patch(x, (0, 0), patch_size=3)
    assert torch.equal(x, original)


def test_stamp_patch_across_channels() -> None:
    x = torch.zeros(1, 3, 32, 32)
    patched = stamp_patch(x, (0, 0), patch_size=2, value=1.0)
    for channel in range(3):
        assert torch.all(patched[0, channel, 0:2, 0:2] == 1.0)
    assert patched.sum() == 3 * 4


def test_default_patch_position_is_bottom_right() -> None:
    assert default_patch_position(28, 3) == (25, 25)
    with pytest.raises(ValueError, match="exceeds"):
        default_patch_position(28, 29)


def test_poison_training_set_counts_labels_and_mask() -> None:
    generator = torch.Generator().manual_seed(0)
    n = 1000
    images = torch.rand(n, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (n,), generator=generator)
    poisoned_images, poisoned_labels, mask = poison_training_set(
        images,
        labels,
        fraction=0.01,
        target_class=7,
        patch_size=3,
        position=(25, 25),
        generator=torch.Generator().manual_seed(1),
    )
    assert int(mask.sum()) == 10
    assert torch.all(poisoned_labels[mask] == 7)
    assert torch.equal(poisoned_labels[~mask], labels[~mask])
    # Poisoned images carry the trigger...
    assert torch.all(poisoned_images[mask][..., 25:28, 25:28] == 1.0)
    # ...and clean images are bit-identical to the originals.
    assert torch.equal(poisoned_images[~mask], images[~mask])


def test_poison_training_set_is_deterministic() -> None:
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(100, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (100,), generator=generator)
    args = {
        "fraction": 0.1,
        "target_class": 3,
        "patch_size": 3,
        "position": (25, 25),
    }
    first = poison_training_set(images, labels, generator=torch.Generator().manual_seed(2), **args)
    second = poison_training_set(images, labels, generator=torch.Generator().manual_seed(2), **args)
    assert torch.equal(first[2], second[2])
    assert torch.equal(first[0], second[0])


def test_poison_fraction_bounds_validated() -> None:
    images = torch.rand(10, 1, 28, 28)
    labels = torch.zeros(10, dtype=torch.long)
    with pytest.raises(ValueError, match="fraction"):
        poison_training_set(
            images,
            labels,
            fraction=1.5,
            target_class=0,
            patch_size=3,
            position=(25, 25),
            generator=torch.Generator().manual_seed(0),
        )


def test_trigger_success_rate_constant_models() -> None:
    images = torch.rand(20, 1, 28, 28)
    # No label equals the target class, so every sample is eligible.
    labels = torch.randint(1, 10, (20,))
    args = {"target_class": 0, "patch_size": 3, "position": (25, 25)}
    always_target = _ConstantPredictor(0)
    never_target = _ConstantPredictor(1)
    device = torch.device("cpu")
    assert trigger_success_rate(
        always_target, images, labels, device=device, **args
    ) == pytest.approx(1.0)
    assert trigger_success_rate(
        never_target, images, labels, device=device, **args
    ) == pytest.approx(0.0)


class _PatchPredictor(nn.Module):
    """Predicts the target class iff the bottom-right patch is saturated and
    the top-left pixel (outside the patch) is bright.

    Unlike a constant predictor this exercises the actual stamping: the
    trigger fires only on images ``trigger_success_rate`` patched, and only
    for the (seeded) half of samples whose top-left pixel is bright.
    """

    def __init__(self, target_class: int) -> None:
        super().__init__()
        self.target_class = target_class

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patched = x[..., 25:28, 25:28].flatten(1).min(dim=1).values == 1.0
        predict_target = patched & (x[:, 0, 0, 0] > 0.5)
        other = (self.target_class + 1) % 10
        logits = torch.zeros(x.shape[0], 10)
        logits[predict_target, self.target_class] = 1.0
        logits[~predict_target, other] = 1.0
        return logits


def test_trigger_success_rate_counts_patched_eligible_images_only() -> None:
    """A patch-sensitive model yields a partial success rate that matches a
    hand count over the eligible subset (true label != target class)."""
    generator = torch.Generator().manual_seed(0)
    n = 40
    images = torch.rand(n, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (n,), generator=generator)
    labels[0] = 3  # one ineligible sample (label == target)...
    images[0, 0, 0, 0] = 0.9  # ...whose gate pixel is bright: must not count
    rate = trigger_success_rate(
        _PatchPredictor(3),
        images,
        labels,
        target_class=3,
        patch_size=3,
        position=(25, 25),
        device=torch.device("cpu"),
    )
    eligible = labels != 3
    expected = float((images[eligible, 0, 0, 0] > 0.5).float().mean())
    assert 0.0 < rate < 1.0  # a genuine mixed case, not all-or-nothing
    assert rate == pytest.approx(expected)


def test_trigger_success_rate_requires_eligible_samples() -> None:
    images = torch.rand(5, 1, 28, 28)
    labels = torch.zeros(5, dtype=torch.long)  # all equal target -> nothing eligible
    with pytest.raises(ValueError, match="different from the target"):
        trigger_success_rate(
            _ConstantPredictor(0),
            images,
            labels,
            target_class=0,
            patch_size=3,
            position=(25, 25),
            device=torch.device("cpu"),
        )


def test_materialise_loader_concatenates() -> None:
    dataset = TensorDataset(torch.zeros(4, 1, 4, 4), torch.zeros(4, dtype=torch.long))
    images, labels = materialise_loader(DataLoader(dataset, batch_size=3))
    assert images.shape == (4, 1, 4, 4)
    assert labels.shape == (4,)
