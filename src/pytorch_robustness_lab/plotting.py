"""Figure builders (matplotlib, Agg backend). Pure functions: data in, Figure out."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from pytorch_robustness_lab.curves import CurvePoint
from pytorch_robustness_lab.train import EpochStats


def plot_training_history(history: list[EpochStats]) -> Figure:
    """Loss and accuracy per epoch, side by side."""
    figure, (loss_axis, acc_axis) = plt.subplots(1, 2, figsize=(9, 3.5))
    epochs = [stats.epoch for stats in history]
    loss_axis.plot(epochs, [stats.train_loss for stats in history], marker="o")
    _style_axis(loss_axis, "epoch", "training loss", "Training loss")
    acc_axis.plot(epochs, [stats.train_accuracy for stats in history], marker="o")
    _style_axis(acc_axis, "epoch", "training accuracy", "Training accuracy")
    figure.tight_layout()
    return figure


def plot_epsilon_curves(curves: dict[str, list[CurvePoint]], title: str) -> Figure:
    """One accuracy-versus-epsilon line per model/attack, on one axis."""
    figure, axis = plt.subplots(figsize=(6, 4))
    for label, points in curves.items():
        axis.plot(
            [point.eps for point in points],
            [point.accuracy for point in points],
            marker="o",
            label=label,
        )
    _style_axis(axis, "epsilon (L-inf budget)", "accuracy", title)
    axis.set_ylim(0.0, 1.0)
    axis.legend()
    figure.tight_layout()
    return figure


def plot_metric_bars(metrics: dict[str, float], title: str) -> Figure:
    """Horizontal bars for a handful of summary metrics (0..1 scale)."""
    figure, axis = plt.subplots(figsize=(6, 3))
    names = list(metrics)
    values = [metrics[name] for name in names]
    axis.barh(names, values)
    _style_axis(axis, "value", "", title)
    axis.set_xlim(0.0, 1.05)
    figure.tight_layout()
    return figure


def _style_axis(axis: Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
