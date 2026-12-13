"""End-to-end CLI tests on the offline synthetic dataset.

One parametrised test drives every ``rlab`` subcommand in-process with tiny
settings and asserts the JSON + PNG artefacts land under ``--out-dir``.
No network access: the synthetic dataset is generated from seeded tensors.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytorch_robustness_lab.cli import main

COMMON = [
    "--dataset",
    "synthetic",
    "--epochs",
    "1",
    "--batch-size",
    "16",
    "--eval-samples",
    "32",
    "--synthetic-train-samples",
    "64",
    "--synthetic-test-samples",
    "32",
    "--log-every",
    "2",
    "--log-level",
    "WARNING",
]

COMMANDS: dict[str, list[str]] = {
    "baseline": [],
    "fgsm": ["--epsilons", "0", "0.1"],
    "pgd": ["--epsilons", "0", "0.1", "--steps", "2"],
    "adv-train": [
        "--epsilons",
        "0",
        "0.1",
        "--adv-eps",
        "0.1",
        "--adv-steps",
        "2",
        "--eval-steps",
        "4",
    ],
    "trigger-patch": ["--fraction", "0.25", "--target-class", "3", "--flag-multiplier", "2.0"],
    "transfer": ["--epsilons", "0", "0.1", "--steps", "2"],
}


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_end_to_end(command: str, tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    argv = [command, *COMMON, *COMMANDS[command], "--out-dir", str(out_dir)]
    assert main(argv) == 0

    run_dir = out_dir / command
    results_path = run_dir / "results.json"
    assert results_path.is_file()
    payload = json.loads(results_path.read_text())
    assert payload["meta"]["experiment"] == command
    assert payload["config"]["runtime"]["dataset"] == "synthetic"
    for figure in payload["figures"]:
        assert (run_dir / figure).is_file()

    if command in {"fgsm", "pgd", "adv-train", "transfer"}:
        assert "curve" in payload or "baseline_curve" in payload or "transfer" in payload
    if command == "adv-train":
        assert payload["config"]["attack"]["steps"] == 2
        assert payload["config"]["eval_attack"]["steps"] == 4
    if command == "trigger-patch":
        assert payload["poisoned_samples"] == 16  # 25% of 64 training samples
        assert payload["expected_poisoned_samples"] == 16
        assert payload["flag_count_per_class"] == 32  # round(2.0 * 16)
        assert 0.0 <= payload["clean_accuracy"] <= 1.0
        assert 0.0 <= payload["trigger_success_rate"] <= 1.0


def test_cli_results_are_reproducible(tmp_path: Path) -> None:
    argv = ["baseline", *COMMON, "--out-dir", str(tmp_path / "run1")]
    assert main(argv) == 0
    argv = ["baseline", *COMMON, "--out-dir", str(tmp_path / "run2")]
    assert main(argv) == 0
    first = json.loads((tmp_path / "run1" / "baseline" / "results.json").read_text())
    second = json.loads((tmp_path / "run2" / "baseline" / "results.json").read_text())
    assert first["clean_accuracy"] == second["clean_accuracy"]
    assert first["history"] == second["history"]


def test_cli_invalid_dataset_exits_via_argparse(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["baseline", "--dataset", "nope"])
    assert excinfo.value.code == 2


def test_cli_failure_returns_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A patch larger than the image fails cleanly with exit code 1."""
    argv = [
        "trigger-patch",
        *COMMON,
        "--patch-size",
        "29",
        "--out-dir",
        str(tmp_path),
    ]
    assert main(argv) == 1
    stderr = capsys.readouterr().err
    assert "command=trigger-patch failed" in stderr
    assert "ValueError" in stderr
