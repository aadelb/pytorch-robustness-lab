"""Unit tests for the from-scratch FGSM and PGD attacks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pytorch_robustness_lab.attacks import craft_adversarial, fgsm_attack, pgd_attack
from pytorch_robustness_lab.config import AttackConfig
from pytorch_robustness_lab.model import SmallCNN

TOLERANCE = 1e-6


@pytest.mark.parametrize("eps", [0.05, 0.3])
def test_fgsm_within_epsilon_ball_and_pixel_range(
    toy_model: SmallCNN,
    toy_batch: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> None:
    x, y = toy_batch
    adv = fgsm_attack(toy_model, x, y, eps)
    assert adv.shape == x.shape
    assert (adv - x).abs().max() <= eps + TOLERANCE
    assert adv.min() >= 0.0
    assert adv.max() <= 1.0


@pytest.mark.parametrize("eps", [0.05, 0.3])
def test_pgd_within_epsilon_ball_and_pixel_range(
    toy_model: SmallCNN,
    toy_batch: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> None:
    x, y = toy_batch
    attack = AttackConfig(eps=eps, steps=3)
    adv = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(3))
    assert adv.shape == x.shape
    assert (adv - x).abs().max() <= eps + TOLERANCE
    assert adv.min() >= 0.0
    assert adv.max() <= 1.0


def test_zero_epsilon_returns_clean_inputs(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    attack = AttackConfig(eps=0.0, steps=3)
    adv = craft_adversarial(toy_model, x, y, attack)
    assert torch.equal(adv, x)


def test_fgsm_is_deterministic(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    first = fgsm_attack(toy_model, x, y, 0.2)
    second = fgsm_attack(toy_model, x, y, 0.2)
    assert torch.equal(first, second)


def test_pgd_deterministic_given_seeded_generator(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    attack = AttackConfig(eps=0.3, steps=3)
    first = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(5))
    second = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, second)


def test_pgd_random_start_depends_on_generator(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    attack = AttackConfig(eps=0.3, steps=3)
    first = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(5))
    second = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(6))
    assert not torch.equal(first, second)


def test_pgd_achieves_at_least_fgsm_loss(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """On a fixed model and batch, PGD should find no-weaker perturbations."""
    x, y = toy_batch
    eps = 0.3
    fgsm_adv = fgsm_attack(toy_model, x, y, eps)
    pgd_adv = pgd_attack(
        toy_model,
        x,
        y,
        AttackConfig(eps=eps, steps=20),
        generator=torch.Generator().manual_seed(9),
    )
    with torch.no_grad():
        fgsm_loss = float(F.cross_entropy(toy_model(fgsm_adv), y))
        pgd_loss = float(F.cross_entropy(toy_model(pgd_adv), y))
    assert pgd_loss >= fgsm_loss


def test_single_step_pgd_without_random_start_equals_fgsm(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    eps = 0.2
    attack = AttackConfig(eps=eps, steps=1, step_size=eps, random_start=False)
    via_pgd = pgd_attack(toy_model, x, y, attack)
    via_fgsm = fgsm_attack(toy_model, x, y, eps)
    assert torch.equal(via_pgd, via_fgsm)


def test_craft_adversarial_dispatches_to_fgsm(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    attack = AttackConfig(eps=0.2, steps=1, random_start=False)
    via_dispatch = craft_adversarial(toy_model, x, y, attack)
    direct = fgsm_attack(toy_model, x, y, 0.2)
    assert torch.equal(via_dispatch, direct)


def test_attacks_do_not_change_model_parameters(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = toy_batch
    before = [p.clone() for p in toy_model.parameters()]
    pgd_attack(toy_model, x, y, AttackConfig(eps=0.3, steps=2))
    for before_p, after_p in zip(before, toy_model.parameters(), strict=True):
        assert torch.equal(before_p, after_p)


def test_pgd_random_start_spans_the_full_epsilon_ball(
    toy_model: SmallCNN, toy_batch: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """Regression: Madry et al. (2018) sample the start uniformly from
    ``[-eps, +eps]`` — not from the four-times-smaller step-size range."""
    _x, y = toy_batch
    x = torch.full_like(_x, 0.5)  # mid-range pixels: the [0, 1] clamp stays idle
    attack = AttackConfig(eps=0.3, steps=1, step_size=0.0)  # a zero step keeps the start
    adv = pgd_attack(toy_model, x, y, attack, generator=torch.Generator().manual_seed(4))
    delta_max = float((adv - x).abs().max())
    # A [-step_size, +step_size] start (= eps/4) never exceeds 0.075.
    assert delta_max > 0.25
    assert delta_max <= 0.3 + TOLERANCE


def test_attacks_leave_batchnorm_statistics_and_mode_untouched() -> None:
    """Regression: attack gradients must run with the model in eval mode, so
    batch-norm running statistics stay frozen and the mode is restored."""
    torch.manual_seed(0)
    norm = nn.BatchNorm1d(8)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 8), norm, nn.Linear(8, 10))
    model.train()
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(16, 1, 28, 28, generator=generator)
    y = torch.randint(0, 10, (16,), generator=generator)
    running_mean_before = norm.running_mean.clone()

    pgd_attack(model, x, y, AttackConfig(eps=0.1, steps=2))
    assert torch.equal(norm.running_mean, running_mean_before)
    assert model.training

    fgsm_attack(model, x, y, 0.1)
    assert torch.equal(norm.running_mean, running_mean_before)
    assert model.training

    model.eval()
    fgsm_attack(model, x, y, 0.1)
    assert not model.training
