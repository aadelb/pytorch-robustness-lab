"""L-infinity evasion attacks implemented from scratch (no attack libraries).

Both attacks return adversarial examples constrained to the epsilon ball
around the originals and to the valid pixel range ``[0, 1]``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pytorch_robustness_lab.config import AttackConfig


def _project(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Clip onto the intersection of the L-inf ball and the pixel range."""
    lower = torch.clamp(x_orig - eps, 0.0, 1.0)
    upper = torch.clamp(x_orig + eps, 0.0, 1.0)
    return torch.clamp(x_adv, lower, upper)


def fgsm_attack(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fast Gradient Sign Method (Goodfellow et al., 2015).

    A single step of size ``eps`` along the sign of the loss gradient. The
    model is switched to eval mode for the gradient computation so layers
    with batch-norm statistics or dropout stay frozen.
    """
    was_training = model.training
    model.eval()
    try:
        x_adv = x.clone().detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        gradient = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            return _project(x + eps * gradient.sign(), x, eps).detach()
    finally:
        model.train(was_training)


def pgd_attack(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    attack: AttackConfig,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Projected Gradient Descent (Madry et al., 2018).

    Starts from a uniform random point in the full epsilon ball
    ``[-eps, +eps]`` when ``random_start`` is set, then takes ``steps``
    sign-gradient steps of ``step_size`` (default ``eps / 4``), projecting
    back onto the ball after every step. Like FGSM, the model runs in eval
    mode throughout so attack gradients never update normalisation
    statistics or activate dropout.
    """
    was_training = model.training
    model.eval()
    try:
        if attack.random_start:
            noise = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
            delta = (2.0 * noise - 1.0) * attack.eps
            x_adv = _project(x + delta, x, attack.eps).detach()
        else:
            x_adv = x.clone().detach()

        step = attack.effective_step_size
        for _ in range(attack.steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            gradient = torch.autograd.grad(loss, x_adv)[0]
            with torch.no_grad():
                x_adv = _project(x_adv + step * gradient.sign(), x, attack.eps).detach()
        return x_adv
    finally:
        model.train(was_training)


def craft_adversarial(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    attack: AttackConfig,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Dispatch to the attack named by the configuration.

    When ``steps == 1``, ``random_start`` is off and no explicit
    ``step_size`` is given, the attack is dispatched to :func:`fgsm_attack`:
    a single full-size step of ``eps`` (FGSM semantics). Note that in that
    configuration ``step_ratio`` has no effect — the step is the whole
    budget, not ``step_ratio * eps``; pass an explicit ``step_size`` to take
    a smaller single step.
    """
    if attack.eps == 0.0:
        return x.clone().detach()
    if attack.steps == 1 and not attack.random_start and attack.step_size is None:
        return fgsm_attack(model, x, y, attack.eps)
    return pgd_attack(model, x, y, attack, generator)
