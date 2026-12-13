"""Shared fixtures and the datasets-marker skip logic.

Tests never touch the network. The few tests that exercise real dataset
downloads are marked ``datasets`` and skipped unless ``--run-datasets`` is
passed explicitly.
"""

from __future__ import annotations

import pytest
import torch

from pytorch_robustness_lab.model import SmallCNN


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-datasets",
        action="store_true",
        help="run tests marked 'datasets' (they download MNIST/CIFAR-10 at runtime)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-datasets"):
        return
    skip = pytest.mark.skip(reason="needs a dataset download; enable with --run-datasets")
    for item in items:
        if "datasets" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def toy_model() -> SmallCNN:
    """A fixed-init SmallCNN so attack tests are reproducible."""
    torch.manual_seed(0)
    return SmallCNN(in_channels=1, side=28, num_classes=10)


@pytest.fixture
def toy_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """A seeded batch of valid images in [0, 1] with labels."""
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(8, 1, 28, 28, generator=generator)
    y = torch.randint(0, 10, (8,), generator=generator)
    return x, y
