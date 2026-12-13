"""``rlab adv-train``: Madry-style PGD adversarial training versus baseline."""

from __future__ import annotations

import logging
from typing import Any

from pytorch_robustness_lab.config import AdvTrainConfig
from pytorch_robustness_lab.curves import epsilon_curve, max_eps_index
from pytorch_robustness_lab.data import build_loaders, make_eval_loader, make_train_loader
from pytorch_robustness_lab.io import metadata, run_directory, save_figure, save_json
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.plotting import plot_epsilon_curves
from pytorch_robustness_lab.seeds import set_global_seed
from pytorch_robustness_lab.train import resolve_device, train_model

logger = logging.getLogger(__name__)

NAME = "adv-train"


def run(cfg: AdvTrainConfig) -> dict[str, Any]:
    """Train one adversarial and one clean model, then compare PGD curves.

    Both models are evaluated with ``cfg.eval_attack`` — deliberately at
    least as strong as the training attack, so the adversarially trained
    model is not graded against the attack it was optimised for.
    """
    device = resolve_device(cfg.runtime.device)

    set_global_seed(cfg.train.seed)
    train_loader, test_loader, info = build_loaders(
        cfg.runtime, cfg.train.seed, cfg.train.batch_size
    )
    robust_model = SmallCNN(info.channels, info.side, info.num_classes)
    train_model(
        robust_model,
        train_loader,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        adversarial=cfg.attack,
        log_every=cfg.runtime.log_every,
        seed=cfg.train.seed,
    )

    set_global_seed(cfg.train.seed)
    baseline_model = SmallCNN(info.channels, info.side, info.num_classes)
    baseline_loader = make_train_loader(train_loader.dataset, cfg.train.batch_size, cfg.train.seed)
    train_model(
        baseline_model,
        baseline_loader,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        device=device,
        log_every=cfg.runtime.log_every,
        seed=cfg.train.seed,
    )

    eval_loader = make_eval_loader(test_loader.dataset, cfg.train.batch_size)
    baseline_points = epsilon_curve(
        baseline_model, eval_loader, device, cfg.eval_attack, cfg.epsilons, cfg.train.seed
    )
    robust_points = epsilon_curve(
        robust_model, eval_loader, device, cfg.eval_attack, cfg.epsilons, cfg.train.seed
    )
    robust_at_max = robust_points[max_eps_index(cfg.epsilons)].accuracy
    baseline_at_max = baseline_points[max_eps_index(cfg.epsilons)].accuracy

    run_dir = run_directory(cfg.runtime.out_dir, NAME)
    figure = plot_epsilon_curves(
        {"baseline": baseline_points, "adversarially trained": robust_points},
        "PGD accuracy vs epsilon: adversarial training vs baseline",
    )
    save_figure(run_dir, "accuracy_vs_epsilon", figure)
    payload = {
        "meta": metadata(NAME),
        "config": cfg,
        "baseline_curve": baseline_points,
        "adv_trained_curve": robust_points,
        "robust_accuracy_at_max_eps": round(robust_at_max, 4),
        "baseline_accuracy_at_max_eps": round(baseline_at_max, 4),
        "figures": ["accuracy_vs_epsilon.png"],
    }
    save_json(run_dir, payload)
    logger.info(
        "experiment=adv-train robust_acc_at_max_eps=%.4f baseline_acc_at_max_eps=%.4f",
        robust_at_max,
        baseline_at_max,
    )
    return payload
