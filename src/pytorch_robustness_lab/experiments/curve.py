"""Shared runner for ``rlab fgsm`` and ``rlab pgd``: accuracy-vs-epsilon curves."""

from __future__ import annotations

import logging
from typing import Any

from pytorch_robustness_lab.config import AttackKind, CurveConfig
from pytorch_robustness_lab.curves import epsilon_curve, max_eps_index
from pytorch_robustness_lab.data import build_loaders
from pytorch_robustness_lab.io import metadata, run_directory, save_figure, save_json
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.plotting import plot_epsilon_curves
from pytorch_robustness_lab.seeds import set_global_seed
from pytorch_robustness_lab.train import evaluate_accuracy, resolve_device, train_model

logger = logging.getLogger(__name__)


def run_curve(cfg: CurveConfig, kind: AttackKind) -> dict[str, Any]:
    """Train a clean model, then sweep the epsilon grid with one attack kind."""
    set_global_seed(cfg.train.seed)
    device = resolve_device(cfg.runtime.device)
    train_loader, test_loader, info = build_loaders(
        cfg.runtime, cfg.train.seed, cfg.train.batch_size
    )
    model = SmallCNN(info.channels, info.side, info.num_classes)
    train_model(
        model,
        train_loader,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        log_every=cfg.runtime.log_every,
        seed=cfg.train.seed,
    )
    clean_accuracy = evaluate_accuracy(model, test_loader, device)
    points = epsilon_curve(model, test_loader, device, cfg.attack, cfg.epsilons, cfg.train.seed)

    run_dir = run_directory(cfg.runtime.out_dir, kind)
    figure = plot_epsilon_curves({kind: points}, f"{kind.upper()} accuracy vs epsilon")
    save_figure(run_dir, "accuracy_vs_epsilon", figure)
    payload = {
        "meta": metadata(kind),
        "config": cfg,
        "attack": kind,
        "clean_accuracy": round(clean_accuracy, 4),
        "curve": points,
        "figures": ["accuracy_vs_epsilon.png"],
    }
    save_json(run_dir, payload)
    logger.info(
        "experiment=%s clean_accuracy=%.4f acc_at_max_eps=%.4f",
        kind,
        clean_accuracy,
        points[max_eps_index(cfg.epsilons)].accuracy,
    )
    return payload
