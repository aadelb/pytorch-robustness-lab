"""Accuracy-versus-epsilon curves for a fixed model and attack."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from pytorch_robustness_lab.attacks import craft_adversarial
from pytorch_robustness_lab.config import AttackConfig
from pytorch_robustness_lab.data import BatchLoader
from pytorch_robustness_lab.train import evaluate_accuracy


@dataclass(frozen=True)
class CurvePoint:
    """Accuracy under one attack budget."""

    eps: float
    accuracy: float


def epsilon_curve(
    model: nn.Module,
    loader: BatchLoader,
    device: torch.device,
    attack: AttackConfig,
    epsilons: tuple[float, ...],
) -> list[CurvePoint]:
    """Evaluate accuracy at each epsilon (eps=0 is a clean-accuracy anchor).

    The loader is deterministic (no shuffle), so points are comparable across
    models evaluated on the same loader.
    """
    points: list[CurvePoint] = []
    for eps in epsilons:
        if eps == 0.0:
            points.append(CurvePoint(eps=0.0, accuracy=evaluate_accuracy(model, loader, device)))
            continue
        model.eval()
        correct = 0
        total = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            adv = craft_adversarial(model, images, labels, attack.with_eps(eps))
            with torch.no_grad():
                predictions = model(adv).argmax(dim=1)
            correct += int((predictions == labels).sum())
            total += labels.numel()
        points.append(CurvePoint(eps=eps, accuracy=correct / total))
    return points
