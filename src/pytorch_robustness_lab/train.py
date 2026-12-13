"""Training and evaluation loops shared by every experiment."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import nn

from pytorch_robustness_lab.attacks import craft_adversarial
from pytorch_robustness_lab.config import AttackConfig
from pytorch_robustness_lab.data import BatchLoader
from pytorch_robustness_lab.seeds import set_global_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochStats:
    """Per-epoch training summary (adversarial loss if adversarial training)."""

    epoch: int
    train_loss: float
    train_accuracy: float


def resolve_device(name: str) -> torch.device:
    """Map ``auto`` to CUDA when available, else CPU; pass other names through."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")  # pragma: no cover - requires a CUDA device
    return torch.device("cpu")


def evaluate_accuracy(model: nn.Module, loader: BatchLoader, device: torch.device) -> float:
    """Fraction of correct predictions over the loader (no gradients)."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum())
            total += labels.numel()
    if total == 0:
        msg = "evaluation loader is empty"
        raise ValueError(msg)
    return correct / total


def train_model(
    model: nn.Module,
    loader: BatchLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    adversarial: AttackConfig | None = None,
    log_every: int = 50,
    seed: int | None = None,
) -> list[EpochStats]:
    """Train ``model`` with Adam; optionally Madry-style on PGD examples.

    When ``adversarial`` is given, every batch is replaced by PGD examples
    crafted against the current model before the optimisation step (the
    attack uses ``autograd.grad``, runs with the model in eval mode and
    never pollutes parameter gradients). When ``seed`` is given the RNG is
    re-seeded at entry, making the training run reproducible regardless of
    randomness consumed before the call.
    """
    if seed is not None:
        set_global_seed(seed)
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[EpochStats] = []
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        for batch_idx, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            if adversarial is not None:
                images = craft_adversarial(model, images, labels, adversarial)
            optimizer.zero_grad()
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            torch.autograd.backward(loss)
            optimizer.step()
            running_loss += float(loss.detach()) * labels.numel()
            running_correct += int((logits.argmax(dim=1) == labels).sum())
            running_total += labels.numel()
            if log_every and batch_idx % log_every == 0:
                logger.info(
                    "epoch=%d batch=%d loss=%.4f running_acc=%.4f",
                    epoch,
                    batch_idx,
                    running_loss / running_total,
                    running_correct / running_total,
                )
        stats = EpochStats(
            epoch=epoch,
            train_loss=running_loss / running_total,
            train_accuracy=running_correct / running_total,
        )
        history.append(stats)
        logger.info(
            "epoch=%d done train_loss=%.4f train_acc=%.4f",
            epoch,
            stats.train_loss,
            stats.train_accuracy,
        )
    return history
