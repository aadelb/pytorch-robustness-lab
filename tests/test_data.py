"""Unit tests for dataset loading (synthetic only by default)."""

from __future__ import annotations

import pytest
import torch

from pytorch_robustness_lab.config import RuntimeConfig
from pytorch_robustness_lab.data import build_loaders, dataset_shape


def _runtime(**overrides: object) -> RuntimeConfig:
    defaults: dict[str, object] = {
        "dataset": "synthetic",
        "synthetic_train_samples": 64,
        "synthetic_test_samples": 32,
        "eval_samples": 32,
    }
    defaults.update(overrides)
    return RuntimeConfig(**defaults)  # type: ignore[arg-type]


def test_synthetic_shapes_and_ranges() -> None:
    train_loader, _test_loader, info = build_loaders(_runtime(), seed=0, batch_size=16)
    assert info.channels == 1
    assert info.side == 28
    assert info.num_classes == 10
    assert info.train_size == 64
    assert info.test_size == 32
    images, labels = next(iter(train_loader))
    assert images.shape == (16, 1, 28, 28)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert labels.min() >= 0 and labels.max() < 10


def test_eval_samples_truncates_test_set() -> None:
    _loader, test_loader, info = build_loaders(_runtime(eval_samples=10), seed=0, batch_size=16)
    assert info.test_size == 10
    total = sum(labels.numel() for _, labels in test_loader)
    assert total == 10


def test_synthetic_loader_is_deterministic_given_seed() -> None:
    first_train, _, _ = build_loaders(_runtime(), seed=123, batch_size=64)
    second_train, _, _ = build_loaders(_runtime(), seed=123, batch_size=64)
    x1, _ = next(iter(first_train))
    x2, _ = next(iter(second_train))
    assert torch.equal(x1, x2)


def test_synthetic_loader_differs_across_seeds() -> None:
    first_train, _, _ = build_loaders(_runtime(), seed=1, batch_size=64)
    second_train, _, _ = build_loaders(_runtime(), seed=2, batch_size=64)
    x1, _ = next(iter(first_train))
    x2, _ = next(iter(second_train))
    assert not torch.equal(x1, x2)


def test_synthetic_mark_encodes_label_quadrant() -> None:
    """The bright 4x4 mark sits in the quadrant indexed by label % 4."""
    train_loader, _, _ = build_loaders(_runtime(), seed=0, batch_size=64)
    images, labels = next(iter(train_loader))
    half = 14
    origins = [(0, 0), (0, half), (half, 0), (half, half)]
    for image, label in zip(images, labels, strict=True):
        row, col = origins[int(label) % 4]
        assert torch.all(image[:, row : row + 4, col : col + 4] == 1.0)


@pytest.mark.parametrize("name", ["mnist", "cifar10", "synthetic"])
def test_dataset_shape_registry(name: str) -> None:
    channels, side, classes = dataset_shape(name)  # type: ignore[arg-type]
    assert channels in (1, 3)
    assert side in (28, 32)
    assert classes == 10


@pytest.mark.datasets
def test_mnist_download_and_batch_shape(tmp_path: object) -> None:
    """End-to-end MNIST load (network); enable with --run-datasets."""
    runtime = _runtime(dataset="mnist", data_dir=tmp_path, eval_samples=64)  # type: ignore[arg-type]
    train_loader, test_loader, info = build_loaders(runtime, seed=0, batch_size=32)
    assert info.train_size == 60_000
    images, _labels = next(iter(train_loader))
    assert images.shape == (32, 1, 28, 28)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert test_loader is not None
