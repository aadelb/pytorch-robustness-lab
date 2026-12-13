"""Result persistence: JSON metrics and PNG figures under ``results/<name>/``."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from pytorch_robustness_lab import __version__


def run_directory(out_dir: Path, name: str) -> Path:
    """Create (once) and return ``<out_dir>/<name>/``."""
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def metadata(experiment: str) -> dict[str, str]:
    """Common metadata recorded in every results file."""
    return {
        "experiment": experiment,
        "rlab_version": __version__,
        "torch_version": torch.__version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def save_json(run_dir: Path, payload: dict[str, Any]) -> Path:
    """Write ``results.json`` (pretty, stable key order) and return its path."""
    path = run_dir / "results.json"
    clean = {key: _to_jsonable(value) for key, value in payload.items()}
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n")
    return path


def save_figure(run_dir: Path, name: str, figure: Figure) -> Path:
    """Write ``<name>.png`` at 150 dpi and close the figure."""
    path = run_dir / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
