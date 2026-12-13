"""Dataset loading for experiments.

Three datasets are supported: ``mnist`` and ``cifar10`` (downloaded at run
time via torchvision into ``data_dir``) and ``synthetic`` (seeded random
tensors with a learnable class-dependent bright quadrant, used by the test
suite and smoke runs because it needs no network).

Every image tensor produced here is in ``[0, 1]``.
"""

from __future__ import annotations

from collections.abc import Sized
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from pytorch_robustness_lab.config import DatasetName, RuntimeConfig
from pytorch_robustness_lab.seeds import make_generator

_MARK_SIZE = 4


class DatasetInfo(NamedTuple):
    """Shape metadata the model constructor and patch placement need."""

    channels: int
    side: int
    num_classes: int
    train_size: int
    test_size: int


class _Shape(NamedTuple):
    channels: int
    side: int
    num_classes: int


_SHAPES: dict[DatasetName, _Shape] = {
    "mnist": _Shape(channels=1, side=28, num_classes=10),
    "cifar10": _Shape(channels=3, side=32, num_classes=10),
    "synthetic": _Shape(channels=1, side=28, num_classes=10),
}

#: A loader whose iteration yields ``(images, labels)`` tensor batches.
BatchLoader = DataLoader[tuple[torch.Tensor, torch.Tensor]]


def dataset_shape(dataset: DatasetName) -> _Shape:
    """Return the image shape and class count for a dataset name."""
    return _SHAPES[dataset]


def _dataset_size(dataset: Dataset[Any]) -> int:
    """Length of a dataset; torch's Dataset protocol itself is not Sized."""
    if not isinstance(dataset, Sized):
        msg = f"dataset type {type(dataset).__name__} does not implement __len__"
        raise TypeError(msg)
    return len(dataset)


def load_datasets(
    runtime: RuntimeConfig, seed: int
) -> tuple[Dataset[Any], Dataset[Any], DatasetInfo]:
    """Load raw train/test datasets and shape info for the configured dataset.

    The test set is deterministically truncated to ``runtime.eval_samples``
    (first-N subset); the train set is complete so poisoning experiments can
    reason about exact counts.
    """
    train_set: Dataset[Any]
    test_set: Dataset[Any]
    if runtime.dataset == "synthetic":
        train_set, test_set = _synthetic_datasets(runtime, seed)
    elif runtime.dataset == "mnist":
        train_set, test_set = _load_mnist(runtime.data_dir)
    else:
        train_set, test_set = _load_cifar10(runtime.data_dir)

    eval_limit = min(runtime.eval_samples, _dataset_size(test_set))
    if eval_limit < _dataset_size(test_set):
        test_set = Subset(test_set, range(eval_limit))

    shape = _SHAPES[runtime.dataset]
    info = DatasetInfo(
        channels=shape.channels,
        side=shape.side,
        num_classes=shape.num_classes,
        train_size=_dataset_size(train_set),
        test_size=_dataset_size(test_set),
    )
    return train_set, test_set, info


def make_train_loader(train_set: Dataset[Any], batch_size: int, seed: int) -> BatchLoader:
    """Shuffling loader with a seeded generator (reproducible data order)."""
    return DataLoader(
        train_set, batch_size=batch_size, shuffle=True, generator=make_generator(seed)
    )


def make_eval_loader(eval_set: Dataset[Any], batch_size: int) -> BatchLoader:
    """Order-preserving loader for evaluation."""
    return DataLoader(eval_set, batch_size=batch_size, shuffle=False)


def build_loaders(
    runtime: RuntimeConfig, seed: int, batch_size: int
) -> tuple[BatchLoader, BatchLoader, DatasetInfo]:
    """Build deterministic train/test loaders for the configured dataset."""
    train_set, test_set, info = load_datasets(runtime, seed)
    return (
        make_train_loader(train_set, batch_size, seed),
        make_eval_loader(test_set, batch_size),
        info,
    )


def _load_mnist(data_dir: Path) -> tuple[Dataset[Any], Dataset[Any]]:  # pragma: no cover
    """Download (once) and return MNIST train/test sets. Requires network."""
    transform = transforms.ToTensor()
    train = datasets.MNIST(str(data_dir), train=True, download=True, transform=transform)
    test = datasets.MNIST(str(data_dir), train=False, download=True, transform=transform)
    return train, test


def _load_cifar10(data_dir: Path) -> tuple[Dataset[Any], Dataset[Any]]:  # pragma: no cover
    """Download (once) and return CIFAR-10 train/test sets. Requires network."""
    transform = transforms.ToTensor()
    train = datasets.CIFAR10(str(data_dir), train=True, download=True, transform=transform)
    test = datasets.CIFAR10(str(data_dir), train=False, download=True, transform=transform)
    return train, test


def _synthetic_datasets(runtime: RuntimeConfig, seed: int) -> tuple[TensorDataset, TensorDataset]:
    """Two offline TensorDatasets with a class-dependent bright quadrant.

    The quadrant carrying the bright 4x4 mark encodes ``label % 4`` over a
    uniform random background, so the data is learnable but not trivial.
    """
    shape = _SHAPES["synthetic"]
    train = _make_synthetic(runtime.synthetic_train_samples, shape, make_generator(seed))
    test = _make_synthetic(runtime.synthetic_test_samples, shape, make_generator(seed + 1))
    return train, test


def _make_synthetic(n: int, shape: _Shape, generator: torch.Generator) -> TensorDataset:
    x = torch.rand(n, shape.channels, shape.side, shape.side, generator=generator)
    y = torch.randint(0, shape.num_classes, (n,), generator=generator)
    half = shape.side // 2
    origins = [(0, 0), (0, half), (half, 0), (half, half)]
    for i, label in enumerate(y.tolist()):
        row, col = origins[label % 4]
        x[i, :, row : row + _MARK_SIZE, col : col + _MARK_SIZE] = 1.0
    return TensorDataset(x, y)
