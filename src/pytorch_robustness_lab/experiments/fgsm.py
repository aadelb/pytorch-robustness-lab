"""``rlab fgsm``: FGSM accuracy-versus-epsilon curve."""

from __future__ import annotations

from typing import Any

from pytorch_robustness_lab.config import CurveConfig
from pytorch_robustness_lab.experiments.curve import run_curve


def run(cfg: CurveConfig) -> dict[str, Any]:
    """FGSM sweep: one gradient-sign step per epsilon budget."""
    return run_curve(cfg, "fgsm")
