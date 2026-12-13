"""``rlab baseline``: clean training and clean test accuracy."""

from __future__ import annotations

import logging
from typing import Any

from pytorch_robustness_lab.config import BaselineConfig
from pytorch_robustness_lab.data import build_loaders
from pytorch_robustness_lab.io import metadata, run_directory, save_figure, save_json
from pytorch_robustness_lab.model import SmallCNN, count_parameters
from pytorch_robustness_lab.plotting import plot_training_history
from pytorch_robustness_lab.seeds import set_global_seed
from pytorch_robustness_lab.train import evaluate_accuracy, resolve_device, train_model

logger = logging.getLogger(__name__)

NAME = "baseline"


def run(cfg: BaselineConfig) -> dict[str, Any]:
    """Train the small CNN cleanly and report test accuracy."""
    set_global_seed(cfg.train.seed)
    device = resolve_device(cfg.runtime.device)
    train_loader, test_loader, info = build_loaders(
        cfg.runtime, cfg.train.seed, cfg.train.batch_size
    )
    model = SmallCNN(info.channels, info.side, info.num_classes)
    history = train_model(
        model,
        train_loader,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        log_every=cfg.runtime.log_every,
        seed=cfg.train.seed,
    )
    clean_accuracy = evaluate_accuracy(model, test_loader, device)

    run_dir = run_directory(cfg.runtime.out_dir, NAME)
    figure = plot_training_history(history)
    save_figure(run_dir, "history", figure)
    payload = {
        "meta": metadata(NAME),
        "config": cfg,
        "parameter_count": count_parameters(model),
        "clean_accuracy": round(clean_accuracy, 4),
        "history": history,
        "figures": ["history.png"],
    }
    save_json(run_dir, payload)
    logger.info(
        "experiment=baseline clean_accuracy=%.4f epochs=%d dataset=%s",
        clean_accuracy,
        cfg.train.epochs,
        cfg.runtime.dataset,
    )
    return payload
