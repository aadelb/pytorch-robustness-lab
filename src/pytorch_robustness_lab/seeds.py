"""Determinism helpers: fixed seeds for every experiment.

All randomness (weight init, data order, PGD random starts, poison index
selection) flows from a single integer seed so runs are reproducible on CPU.
"""

from __future__ import annotations

import random

import torch


def set_global_seed(seed: int) -> None:
    """Seed Python and PyTorch RNGs for the current process."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - requires a CUDA device
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int) -> torch.Generator:
    """Return a fresh :class:`torch.Generator` seeded with ``seed``."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def derive_seed(base: int, offset: int) -> int:
    """Derive a dependent seed, e.g. for a second independently trained model."""
    return base + 10_000 * offset
