"""Unit tests for frozen experiment configs."""

from __future__ import annotations

import dataclasses

import pytest

from pytorch_robustness_lab.config import (
    EPSILON_GRID,
    AdvTrainConfig,
    AttackConfig,
    BaselineConfig,
    CurveConfig,
    PoisonConfig,
    RuntimeConfig,
    TrainConfig,
)


def test_configs_are_frozen() -> None:
    config = BaselineConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.train.epochs = 5  # type: ignore[misc]


def test_default_epsilon_grid_matches_spec() -> None:
    assert EPSILON_GRID == (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def test_attack_effective_step_size_defaults_to_quarter_eps() -> None:
    attack = AttackConfig(eps=0.3)
    assert attack.effective_step_size == pytest.approx(0.075)


def test_attack_explicit_step_size_wins() -> None:
    attack = AttackConfig(eps=0.3, step_size=0.01)
    assert attack.effective_step_size == 0.01


def test_with_eps_retargets_and_keeps_other_fields() -> None:
    attack = AttackConfig(eps=0.3, steps=7)
    retargeted = attack.with_eps(0.1)
    assert retargeted.eps == 0.1
    assert retargeted.steps == 7


def test_poison_defaults() -> None:
    config = PoisonConfig()
    assert config.fraction == 0.01
    assert config.patch_size == 3
    assert config.target_class == 0
    assert config.flag_multiplier == 1.5  # Tran et al. (2018) budget multiplier


def test_adv_train_eval_attack_is_stronger_than_the_training_attack() -> None:
    """Regression: evaluation must use at least as strong an attack as
    training, so robustness is not graded against the training attack."""
    config = AdvTrainConfig()
    assert config.attack.steps == 7
    assert config.eval_attack.steps >= config.attack.steps


def test_runtime_defaults_are_cpu_friendly() -> None:
    runtime = RuntimeConfig()
    assert runtime.dataset == "mnist"
    assert runtime.eval_samples == 1000


def test_train_defaults() -> None:
    train = TrainConfig()
    assert train.epochs == 2
    assert train.batch_size == 128
    assert train.seed == 0


def test_curve_config_composition() -> None:
    config = CurveConfig()
    assert config.attack.eps == 0.3
    assert config.epsilons == EPSILON_GRID
