"""``rlab trigger-patch``: backdoor poisoning plus spectral-signature detection."""

from __future__ import annotations

import logging
from typing import Any

from torch.utils.data import TensorDataset

from pytorch_robustness_lab.config import PoisonConfig
from pytorch_robustness_lab.data import load_datasets, make_eval_loader, make_train_loader
from pytorch_robustness_lab.detection import (
    detection_report,
    penultimate_activations,
    per_class_spectral_flags,
)
from pytorch_robustness_lab.io import metadata, run_directory, save_figure, save_json
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.plotting import plot_metric_bars
from pytorch_robustness_lab.poisoning import (
    default_patch_position,
    materialise_loader,
    poison_training_set,
    trigger_success_rate,
)
from pytorch_robustness_lab.seeds import make_generator, set_global_seed
from pytorch_robustness_lab.train import evaluate_accuracy, resolve_device, train_model

logger = logging.getLogger(__name__)

NAME = "trigger-patch"
_MATERIALISE_BATCH = 512


def run(cfg: PoisonConfig) -> dict[str, Any]:
    """Poison, train, measure the backdoor, then try to detect the poison."""
    set_global_seed(cfg.train.seed)
    device = resolve_device(cfg.runtime.device)
    train_set, test_set, info = load_datasets(cfg.runtime, cfg.train.seed)

    position = default_patch_position(info.side, cfg.patch_size)
    train_x, train_y = materialise_loader(make_eval_loader(train_set, _MATERIALISE_BATCH))
    poisoned_x, poisoned_y, poison_mask = poison_training_set(
        train_x,
        train_y,
        fraction=cfg.fraction,
        target_class=cfg.target_class,
        patch_size=cfg.patch_size,
        position=position,
        generator=make_generator(cfg.train.seed + 7),
    )
    poisoned_set = TensorDataset(poisoned_x, poisoned_y)
    train_loader = make_train_loader(poisoned_set, cfg.train.batch_size, cfg.train.seed)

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

    test_loader = make_eval_loader(test_set, cfg.train.batch_size)
    clean_accuracy = evaluate_accuracy(model, test_loader, device)
    test_x, test_y = materialise_loader(test_loader)
    success = trigger_success_rate(
        model,
        test_x,
        test_y,
        target_class=cfg.target_class,
        patch_size=cfg.patch_size,
        position=position,
        device=device,
    )

    activation_loader = make_eval_loader(poisoned_set, _MATERIALISE_BATCH)
    activations = penultimate_activations(model, activation_loader, device)
    _train_images, poisoned_labels = materialise_loader(activation_loader)
    # Defence-side budget: the detector only knows the assumed poison rate,
    # never the ground-truth mask. Tran et al. (2018) flag a fixed count per
    # class, sized as a multiplier of the expected total number of poisons.
    expected_poisons = round(cfg.fraction * train_x.shape[0])
    flag_count = round(cfg.flag_multiplier * expected_poisons)
    flagged = per_class_spectral_flags(activations, poisoned_labels, flag_count)
    report = detection_report(poison_mask, flagged)

    run_dir = run_directory(cfg.runtime.out_dir, NAME)
    figure = plot_metric_bars(
        {
            "clean accuracy": clean_accuracy,
            "trigger success rate": success,
            "detection precision": report["precision"],
            "detection recall": report["recall"],
        },
        "Backdoor impact and detection",
    )
    save_figure(run_dir, "summary", figure)
    payload = {
        "meta": metadata(NAME),
        "config": cfg,
        "poisoned_samples": int(poison_mask.sum()),
        "expected_poisoned_samples": expected_poisons,
        "flag_count_per_class": flag_count,
        "clean_accuracy": round(clean_accuracy, 4),
        "trigger_success_rate": round(success, 4),
        "detection": report,
        "figures": ["summary.png"],
    }
    save_json(run_dir, payload)
    logger.info(
        "experiment=trigger-patch clean_accuracy=%.4f trigger_success=%.4f "
        "precision=%.4f recall=%.4f",
        clean_accuracy,
        success,
        report["precision"],
        report["recall"],
    )
    return payload
