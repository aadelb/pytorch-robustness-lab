"""Command line interface: ``rlab <experiment>`` with one subcommand each.

Every subcommand builds a frozen config from arguments, runs the matching
experiment and returns exit code 0 on success, 1 on failure (the traceback
is logged, never swallowed silently).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pytorch_robustness_lab import __version__
from pytorch_robustness_lab.config import (
    EPSILON_GRID,
    AdvTrainConfig,
    AttackConfig,
    BaselineConfig,
    CurveConfig,
    PoisonConfig,
    RuntimeConfig,
    TrainConfig,
    TransferConfig,
)
from pytorch_robustness_lab.experiments import (
    adv_train,
    baseline,
    fgsm,
    pgd,
    transfer,
    trigger_patch,
)
from pytorch_robustness_lab.log import configure_logging

logger = logging.getLogger(__name__)


def _add_common(parser: argparse.ArgumentParser) -> None:
    """Options shared by every subcommand."""
    parser.add_argument("--dataset", choices=["mnist", "cifar10", "synthetic"], default="mnist")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu' or 'cuda'")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--synthetic-train-samples", type=int, default=512)
    parser.add_argument("--synthetic-test-samples", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--log-level", default="INFO")


def _add_epsilons(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=list(EPSILON_GRID),
        help="L-inf budgets for the accuracy curve (eps=0 anchors clean accuracy)",
    )


def _add_pgd_options(parser: argparse.ArgumentParser) -> None:
    """Multi-step attack options (PGD-style subcommands)."""
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument(
        "--no-random-start",
        dest="random_start",
        action="store_false",
        help="disable the uniform random start inside the epsilon ball",
    )


def _runtime(args: argparse.Namespace) -> RuntimeConfig:
    return RuntimeConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        device=args.device,
        eval_samples=args.eval_samples,
        synthetic_train_samples=args.synthetic_train_samples,
        synthetic_test_samples=args.synthetic_test_samples,
        log_every=args.log_every,
    )


def _train(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)


def _build_baseline(args: argparse.Namespace) -> BaselineConfig:
    return BaselineConfig(runtime=_runtime(args), train=_train(args))


def _build_fgsm(args: argparse.Namespace) -> CurveConfig:
    return CurveConfig(
        runtime=_runtime(args),
        train=_train(args),
        attack=AttackConfig(eps=max(args.epsilons), steps=1, random_start=False),
        epsilons=tuple(args.epsilons),
    )


def _build_curve(args: argparse.Namespace) -> CurveConfig:
    return CurveConfig(
        runtime=_runtime(args),
        train=_train(args),
        attack=AttackConfig(
            eps=max(args.epsilons),
            steps=args.steps,
            step_size=args.step_size,
            random_start=args.random_start,
        ),
        epsilons=tuple(args.epsilons),
    )


def _build_adv_train(args: argparse.Namespace) -> AdvTrainConfig:
    return AdvTrainConfig(
        runtime=_runtime(args),
        train=_train(args),
        attack=AttackConfig(eps=args.adv_eps, steps=args.adv_steps),
        eval_attack=AttackConfig(eps=max(args.epsilons), steps=args.eval_steps),
        epsilons=tuple(args.epsilons),
    )


def _build_poison(args: argparse.Namespace) -> PoisonConfig:
    return PoisonConfig(
        runtime=_runtime(args),
        train=_train(args),
        fraction=args.fraction,
        target_class=args.target_class,
        patch_size=args.patch_size,
        flag_multiplier=args.flag_multiplier,
    )


def _build_transfer(args: argparse.Namespace) -> TransferConfig:
    return TransferConfig(
        runtime=_runtime(args),
        train=_train(args),
        attack=AttackConfig(
            eps=max(args.epsilons),
            steps=args.steps,
            step_size=args.step_size,
            random_start=args.random_start,
        ),
        epsilons=tuple(args.epsilons),
    )


def build_parser() -> argparse.ArgumentParser:
    """Assemble the ``rlab`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="rlab",
        description="PyTorch robustness experiments (FGSM/PGD, adversarial training, "
        "backdoor poisoning, transfer). Results land under --out-dir as JSON + PNG.",
    )
    parser.add_argument("--version", action="version", version=f"rlab {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline_parser = subparsers.add_parser(
        "baseline", help="train the small CNN cleanly and report accuracy"
    )
    _add_common(baseline_parser)
    baseline_parser.set_defaults(runner=baseline.run, builder=_build_baseline)

    fgsm_parser = subparsers.add_parser("fgsm", help="FGSM accuracy-versus-epsilon curve")
    _add_common(fgsm_parser)
    _add_epsilons(fgsm_parser)
    fgsm_parser.set_defaults(runner=fgsm.run, builder=_build_fgsm)

    pgd_parser = subparsers.add_parser("pgd", help="PGD accuracy-versus-epsilon curve")
    _add_common(pgd_parser)
    _add_epsilons(pgd_parser)
    _add_pgd_options(pgd_parser)
    pgd_parser.set_defaults(runner=pgd.run, builder=_build_curve)

    adv_parser = subparsers.add_parser(
        "adv-train", help="Madry-style PGD adversarial training versus baseline"
    )
    _add_common(adv_parser)
    _add_epsilons(adv_parser)
    adv_parser.add_argument("--adv-eps", type=float, default=0.3)
    adv_parser.add_argument("--adv-steps", type=int, default=7)
    adv_parser.add_argument(
        "--eval-steps",
        type=int,
        default=10,
        help="PGD steps used to evaluate both models (stronger than --adv-steps)",
    )
    adv_parser.set_defaults(runner=adv_train.run, builder=_build_adv_train)

    poison_parser = subparsers.add_parser(
        "trigger-patch", help="backdoor poisoning with spectral-signature detection"
    )
    _add_common(poison_parser)
    poison_parser.add_argument("--fraction", type=float, default=0.01)
    poison_parser.add_argument("--target-class", type=int, default=0)
    poison_parser.add_argument("--patch-size", type=int, default=3)
    poison_parser.add_argument(
        "--flag-multiplier",
        type=float,
        default=1.5,
        help="spectral detector flags round(multiplier * expected poisons) per class",
    )
    poison_parser.set_defaults(runner=trigger_patch.run, builder=_build_poison)

    transfer_parser = subparsers.add_parser(
        "transfer", help="evaluate source-model attacks on an independent target model"
    )
    _add_common(transfer_parser)
    _add_epsilons(transfer_parser)
    _add_pgd_options(transfer_parser)
    transfer_parser.set_defaults(runner=transfer.run, builder=_build_transfer)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: parse, run, and translate failures into exit code 1."""
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    logger.info(
        "rlab version=%s command=%s dataset=%s seed=%d device=%s",
        __version__,
        args.command,
        args.dataset,
        args.seed,
        args.device,
    )
    try:
        config = args.builder(args)
        payload = args.runner(config)
    except Exception:
        logger.exception("command=%s failed", args.command)
        return 1
    logger.info("command=%s done figures=%s", args.command, payload.get("figures", []))
    return 0
