"""Frozen dataclass configurations for every experiment.

Configs are plain immutable values: the CLI builds one from command line
arguments and hands it to the experiment runner. No module-level mutable
state anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

DatasetName = Literal["mnist", "cifar10", "synthetic"]
AttackKind = Literal["fgsm", "pgd"]

#: Epsilon grid for accuracy-versus-epsilon curves (L-infinity budget).
EPSILON_GRID: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


@dataclass(frozen=True)
class RuntimeConfig:
    """Dataset, output and device settings shared by all experiments."""

    dataset: DatasetName = "mnist"
    data_dir: Path = Path("data")
    out_dir: Path = Path("results")
    device: str = "auto"
    eval_samples: int = 1000
    synthetic_train_samples: int = 512
    synthetic_test_samples: int = 256
    log_every: int = 50


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings for the small CNN."""

    epochs: int = 2
    batch_size: int = 128
    lr: float = 1e-3
    seed: int = 0


@dataclass(frozen=True)
class AttackConfig:
    """Settings for one L-infinity attack.

    ``step_size`` defaults to ``step_ratio * eps`` when left as ``None``
    (a quarter of the budget, a common rule of thumb).
    """

    eps: float
    steps: int = 10
    step_size: float | None = None
    step_ratio: float = 0.25
    random_start: bool = True

    def with_eps(self, eps: float) -> AttackConfig:
        """Return the same attack re-targeted at a different epsilon."""
        return replace(self, eps=eps)

    @property
    def effective_step_size(self) -> float:
        """Step size actually used: explicit override or ``step_ratio * eps``."""
        if self.step_size is not None:
            return self.step_size
        return self.step_ratio * self.eps


@dataclass(frozen=True)
class BaselineConfig:
    """``rlab baseline``: clean training only."""

    runtime: RuntimeConfig = RuntimeConfig()
    train: TrainConfig = TrainConfig()


@dataclass(frozen=True)
class CurveConfig:
    """``rlab fgsm`` / ``rlab pgd``: accuracy-versus-epsilon curves."""

    runtime: RuntimeConfig = RuntimeConfig()
    train: TrainConfig = TrainConfig()
    attack: AttackConfig = AttackConfig(eps=0.3)
    epsilons: tuple[float, ...] = EPSILON_GRID


@dataclass(frozen=True)
class AdvTrainConfig:
    """``rlab adv-train``: Madry-style PGD adversarial training.

    ``attack`` is the (weaker) attack used *during* training;
    ``eval_attack`` is the stronger attack both models are evaluated with,
    so the reported curves are not flattered by evaluating against the
    training attack.
    """

    runtime: RuntimeConfig = RuntimeConfig()
    train: TrainConfig = TrainConfig()
    attack: AttackConfig = AttackConfig(eps=0.3, steps=7)
    eval_attack: AttackConfig = AttackConfig(eps=0.3, steps=10)
    epsilons: tuple[float, ...] = EPSILON_GRID


@dataclass(frozen=True)
class PoisonConfig:
    """``rlab trigger-patch``: backdoor poisoning plus spectral detection.

    ``flag_multiplier`` follows Tran et al. (2018): the detector flags
    ``round(flag_multiplier * fraction * n_train)`` samples *per class* —
    1.5x the expected number of poisoned points in the whole training set,
    applied to every class because the poisoned class is unknown.
    """

    runtime: RuntimeConfig = RuntimeConfig()
    train: TrainConfig = TrainConfig()
    fraction: float = 0.01
    target_class: int = 0
    patch_size: int = 3
    flag_multiplier: float = 1.5


@dataclass(frozen=True)
class TransferConfig:
    """``rlab transfer``: attacks crafted on a source, evaluated on a target.

    The target model is trained independently (different init and data order
    via a derived seed).
    """

    runtime: RuntimeConfig = RuntimeConfig()
    train: TrainConfig = TrainConfig()
    attack: AttackConfig = AttackConfig(eps=0.3)
    epsilons: tuple[float, ...] = EPSILON_GRID
    target_seed_offset: int = 1
