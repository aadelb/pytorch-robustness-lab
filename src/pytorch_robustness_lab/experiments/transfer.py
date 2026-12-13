"""``rlab transfer``: perturbations crafted on one model, scored on another."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from pytorch_robustness_lab.attacks import craft_adversarial
from pytorch_robustness_lab.config import AttackConfig, TransferConfig
from pytorch_robustness_lab.curves import CurvePoint, max_eps_index
from pytorch_robustness_lab.data import BatchLoader, build_loaders
from pytorch_robustness_lab.io import metadata, run_directory, save_figure, save_json
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.plotting import plot_epsilon_curves
from pytorch_robustness_lab.seeds import derive_seed, set_global_seed
from pytorch_robustness_lab.train import evaluate_accuracy, resolve_device, train_model

logger = logging.getLogger(__name__)

NAME = "transfer"


@dataclass(frozen=True)
class TransferPoint:
    """Accuracy of one attack's perturbations on source and target models."""

    eps: float
    source_accuracy: float
    target_accuracy: float


def run(cfg: TransferConfig) -> dict[str, Any]:
    """Train two independent models; evaluate transferred attacks on both."""
    device = resolve_device(cfg.runtime.device)
    target_seed = derive_seed(cfg.train.seed, cfg.target_seed_offset)

    set_global_seed(cfg.train.seed)
    source_train, test_loader, info = build_loaders(
        cfg.runtime, cfg.train.seed, cfg.train.batch_size
    )
    source_model = SmallCNN(info.channels, info.side, info.num_classes)
    train_model(
        source_model,
        source_train,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        log_every=cfg.runtime.log_every,
        seed=cfg.train.seed,
    )

    set_global_seed(target_seed)
    target_train, _target_test, _ = build_loaders(cfg.runtime, target_seed, cfg.train.batch_size)
    target_model = SmallCNN(info.channels, info.side, info.num_classes)
    train_model(
        target_model,
        target_train,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        log_every=cfg.runtime.log_every,
        seed=target_seed,
    )

    attacks: dict[str, AttackConfig] = {
        "fgsm": AttackConfig(eps=cfg.attack.eps, steps=1, random_start=False),
        "pgd": cfg.attack,
    }
    records = {
        name: _sweep(
            source_model, target_model, test_loader, device, attack, cfg.epsilons, cfg.train.seed
        )
        for name, attack in attacks.items()
    }

    # Both clean accuracies use the same shared test loader as the sweep, so
    # target_clean_accuracy agrees with the eps=0 point of the curves.
    source_clean = evaluate_accuracy(source_model, test_loader, device)
    target_clean = evaluate_accuracy(target_model, test_loader, device)
    curves = {
        f"{name} transferred": [CurvePoint(p.eps, p.target_accuracy) for p in points]
        for name, points in records.items()
    }
    curves["clean target accuracy"] = [CurvePoint(e, target_clean) for e in cfg.epsilons]

    run_dir = run_directory(cfg.runtime.out_dir, NAME)
    figure = plot_epsilon_curves(curves, "Transfer of FGSM/PGD perturbations to a second model")
    save_figure(run_dir, "transfer", figure)
    payload = {
        "meta": metadata(NAME),
        "config": cfg,
        "source_clean_accuracy": round(source_clean, 4),
        "target_clean_accuracy": round(target_clean, 4),
        "transfer": dict(records),
        "figures": ["transfer.png"],
    }
    save_json(run_dir, payload)
    at_max = max_eps_index(cfg.epsilons)
    logger.info(
        "experiment=transfer source_clean=%.4f target_clean=%.4f "
        "target_acc_fgsm_max_eps=%.4f target_acc_pgd_max_eps=%.4f",
        source_clean,
        target_clean,
        records["fgsm"][at_max].target_accuracy,
        records["pgd"][at_max].target_accuracy,
    )
    return payload


def _sweep(
    source_model: SmallCNN,
    target_model: SmallCNN,
    loader: BatchLoader,
    device: torch.device,
    attack: AttackConfig,
    epsilons: tuple[float, ...],
    seed: int | None = None,
) -> list[TransferPoint]:
    """Craft on the source at each epsilon; measure accuracy on both models.

    When ``seed`` is given the RNG is re-seeded first so the PGD random
    starts are identical across experiments that share the seed.
    """
    if seed is not None:
        set_global_seed(seed)
    source_model.eval()
    target_model.eval()
    points: list[TransferPoint] = []
    for eps in epsilons:
        source_correct = 0
        target_correct = 0
        total = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if eps == 0.0:
                adv = images
            else:
                adv = craft_adversarial(source_model, images, labels, attack.with_eps(eps))
            with torch.no_grad():
                source_pred = source_model(adv).argmax(dim=1)
                target_pred = target_model(adv).argmax(dim=1)
            source_correct += int((source_pred == labels).sum())
            target_correct += int((target_pred == labels).sum())
            total += labels.numel()
        points.append(
            TransferPoint(
                eps=eps,
                source_accuracy=source_correct / total,
                target_accuracy=target_correct / total,
            )
        )
    return points
