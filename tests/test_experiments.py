"""Runner-level tests for cross-experiment comparability guarantees.

Each test drives an experiment runner end-to-end on the tiny offline
synthetic dataset and asserts the property an independent review found
missing: evaluation must use the stronger configured attack, and every
accuracy must be measured on the one shared test loader.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pytorch_robustness_lab.config import (
    AdvTrainConfig,
    AttackConfig,
    RuntimeConfig,
    TrainConfig,
    TransferConfig,
)
from pytorch_robustness_lab.curves import CurvePoint
from pytorch_robustness_lab.data import BatchLoader
from pytorch_robustness_lab.experiments import adv_train, transfer


def _tiny_runtime(out_dir: Path) -> RuntimeConfig:
    return RuntimeConfig(
        dataset="synthetic",
        out_dir=out_dir,
        synthetic_train_samples=48,
        synthetic_test_samples=24,
        eval_samples=24,
        log_every=0,
    )


def test_adv_train_evaluates_with_the_stronger_eval_attack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: both curves must be produced by ``eval_attack``, not by
    the weaker attack the robust model was trained against."""
    seen: list[AttackConfig] = []
    original = adv_train.epsilon_curve

    def spy(
        model: object,
        loader: BatchLoader,
        device: object,
        attack: AttackConfig,
        epsilons: tuple[float, ...],
        seed: int | None = None,
    ) -> list[CurvePoint]:
        seen.append(attack)
        return original(model, loader, device, attack, epsilons, seed)  # type: ignore[arg-type]

    monkeypatch.setattr(adv_train, "epsilon_curve", spy)
    cfg = AdvTrainConfig(
        runtime=_tiny_runtime(tmp_path),
        train=TrainConfig(epochs=1, batch_size=16, seed=0),
        attack=AttackConfig(eps=0.1, steps=2),
        eval_attack=AttackConfig(eps=0.1, steps=5),
        epsilons=(0.0, 0.1),
    )
    adv_train.run(cfg)
    assert seen, "epsilon_curve was never called"
    assert all(attack.steps == 5 for attack in seen)


def test_transfer_clean_accuracies_use_the_shared_test_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the target's clean accuracy must be measured on the same
    test loader as the sweep (and the source), not on a second, differently
    seeded test set built for the target model."""
    loader_ids: list[int] = []
    original = transfer.evaluate_accuracy

    def spy(model: object, loader: BatchLoader, device: object) -> float:
        loader_ids.append(id(loader))
        return original(model, loader, device)  # type: ignore[arg-type]

    monkeypatch.setattr(transfer, "evaluate_accuracy", spy)
    cfg = TransferConfig(
        runtime=_tiny_runtime(tmp_path),
        train=TrainConfig(epochs=1, batch_size=16, seed=0),
        attack=AttackConfig(eps=0.1, steps=2),
        epsilons=(0.0, 0.1),
    )
    payload = transfer.run(cfg)

    # source_clean and target_clean are the only two evaluate_accuracy calls
    # and must run on one and the same loader object.
    assert len(loader_ids) == 2
    assert loader_ids[0] == loader_ids[1]

    fgsm_curve = payload["transfer"]["fgsm"]
    anchor = next(point for point in fgsm_curve if point.eps == 0.0)
    assert payload["target_clean_accuracy"] == pytest.approx(anchor.target_accuracy, abs=1e-12)
