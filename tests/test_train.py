"""Unit tests for training and evaluation loops (tiny synthetic data)."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_robustness_lab.config import AttackConfig, RuntimeConfig
from pytorch_robustness_lab.data import build_loaders
from pytorch_robustness_lab.model import SmallCNN
from pytorch_robustness_lab.seeds import set_global_seed
from pytorch_robustness_lab.train import evaluate_accuracy, resolve_device, train_model


def _tiny_runtime() -> RuntimeConfig:
    return RuntimeConfig(
        dataset="synthetic",
        synthetic_train_samples=64,
        synthetic_test_samples=32,
        eval_samples=32,
    )


def _tiny_loader(batch_size: int = 32) -> tuple[DataLoader, DataLoader]:
    runtime = _tiny_runtime()
    train_loader, test_loader, _info = build_loaders(runtime, seed=0, batch_size=batch_size)
    return train_loader, test_loader


def test_training_reduces_loss() -> None:
    train_loader, _ = _tiny_loader()
    set_global_seed(0)
    model = SmallCNN()
    history = train_model(
        model, train_loader, epochs=2, lr=5e-3, device=torch.device("cpu"), log_every=1
    )
    assert len(history) == 2
    assert history[-1].train_loss < history[0].train_loss


def test_training_is_deterministic_given_seed() -> None:
    histories = []
    parameters = []
    for _ in range(2):
        train_loader, _ = _tiny_loader()
        set_global_seed(42)
        model = SmallCNN()
        history = train_model(
            model, train_loader, epochs=1, lr=1e-3, device=torch.device("cpu"), log_every=1
        )
        histories.append(history)
        parameters.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert histories[0] == histories[1]
    assert torch.equal(parameters[0], parameters[1])


def test_evaluate_accuracy_matches_manual_count() -> None:
    _train_loader, test_loader = _tiny_loader()
    set_global_seed(1)
    model = SmallCNN().eval()
    manual_correct = 0
    manual_total = 0
    with torch.no_grad():
        for x, y in test_loader:
            manual_correct += int((model(x).argmax(dim=1) == y).sum())
            manual_total += y.numel()
    accuracy = evaluate_accuracy(model, test_loader, torch.device("cpu"))
    assert accuracy == pytest.approx(manual_correct / manual_total)
    assert 0.0 <= accuracy <= 1.0


def test_evaluate_accuracy_empty_loader_raises() -> None:
    model = SmallCNN().eval()
    empty = DataLoader(TensorDataset(torch.empty(0, 1, 28, 28), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        evaluate_accuracy(model, empty, torch.device("cpu"))


def test_adversarial_training_runs_and_stays_finite() -> None:
    train_loader, _ = _tiny_loader(batch_size=32)
    set_global_seed(0)
    model = SmallCNN()
    history = train_model(
        model,
        train_loader,
        epochs=1,
        lr=1e-3,
        device=torch.device("cpu"),
        adversarial=AttackConfig(eps=0.1, steps=2),
        log_every=1,
    )
    assert len(history) == 1
    assert torch.isfinite(torch.tensor(history[0].train_loss))


def test_adversarial_batches_differ_from_clean_within_the_ball() -> None:
    """Regression: the optimisation step must actually run on PGD examples,
    not on the clean batch the loader handed over."""
    clean_loader, _ = _tiny_loader(batch_size=16)
    clean_batches = [images.clone() for images, _labels in clean_loader]
    # A fresh loader with the same seed replays the same first-epoch order.
    train_loader, _ = _tiny_loader(batch_size=16)
    set_global_seed(0)
    model = SmallCNN()
    seen: list[torch.Tensor] = []

    def record_inputs(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        seen.append(inputs[0].detach().clone())

    model.register_forward_pre_hook(record_inputs)
    train_model(
        model,
        train_loader,
        epochs=1,
        lr=1e-3,
        device=torch.device("cpu"),
        adversarial=AttackConfig(eps=0.3, steps=2, random_start=False),
        log_every=1,
    )
    # Per batch the model sees 2 attack forwards (PGD gradients) then the
    # optimisation forward on the adversarial batch.
    optimisation_forwards = seen[2::3]
    assert len(optimisation_forwards) == len(clean_batches)
    for adv, clean in zip(optimisation_forwards, clean_batches, strict=True):
        assert not torch.equal(adv, clean)
        assert float((adv - clean).abs().max()) <= 0.3 + 1e-6


def test_resolve_device_auto_falls_back_to_cpu() -> None:
    if torch.cuda.is_available():
        pytest.skip("host has CUDA; auto resolves to cuda here")
    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_passes_name_through() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
