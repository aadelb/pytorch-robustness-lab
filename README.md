# pytorch-robustness-lab

A small, readable laboratory for model-robustness experiments in plain PyTorch.
Classifiers that look accurate on a held-out test set can still fail
catastrophically when an attacker perturbs inputs by an amount no human would
notice (evasion), or when a small fraction of the training data carries a
hidden trigger (backdoor poisoning). This project reproduces both failure
modes — and the standard mitigations — on MNIST with a compact CNN, entirely
on CPU and in minutes. Attacks (FGSM, PGD) are implemented from scratch with
no attack libraries, so every line of the threat model can be audited, and
every experiment writes machine-readable JSON alongside a PNG figure.

## What it measures

| Subcommand | Question it answers | Artefacts (`results/<name>/`) |
|---|---|---|
| `rlab baseline` | What clean accuracy does the small CNN reach? | `results.json`, `history.png` |
| `rlab fgsm` | How fast does accuracy fall under single-step evasion? | `results.json`, `accuracy_vs_epsilon.png` |
| `rlab pgd` | How fast under a stronger multi-step attack? | `results.json`, `accuracy_vs_epsilon.png` |
| `rlab adv-train` | How much does Madry-style adversarial training help? | `results.json`, `accuracy_vs_epsilon.png` |
| `rlab trigger-patch` | Does a 1% poisoned backdoor hijack the model, and can spectral signatures find it? | `results.json`, `summary.png` |
| `rlab transfer` | Do perturbations crafted on one model fool a different model? | `results.json`, `transfer.png` |

All experiments sweep the L-infinity budget ε over `{0, 0.05, 0.1, 0.15, 0.2,
0.25, 0.3}` (pixel values in `[0, 1]`), use fixed seeds, and run on CPU with
the default settings in minutes.

## Install

Python 3.11 or newer, in a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

**Torch CPU wheels** — on Linux the default `torch` wheel bundles CUDA and is
very large; install the CPU-only build first (skip this on macOS, where the
default wheel is CPU-only):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then:

```bash
pip install -e .            # the rlab console script
pip install -e ".[dev]"     # + pytest, ruff, mypy for development
```

MNIST is downloaded by torchvision on first use into `./data` (never during
tests). `--dataset cifar10` switches the same experiments to CIFAR-10.

## Quick start

Train the baseline model (first run downloads MNIST):

```console
$ rlab baseline
```

```console
$ rlab baseline
2026-12-13T03:58:46 | INFO | pytorch_robustness_lab.cli | rlab version=0.1.0 command=baseline dataset=mnist seed=0 device=auto
2026-12-13T04:02:58 | INFO | pytorch_robustness_lab.train | epoch=1 batch=50 loss=0.9873 running_acc=0.7025
2026-12-13T04:03:07 | INFO | pytorch_robustness_lab.train | epoch=1 batch=150 loss=0.4888 running_acc=0.8534
2026-12-13T04:03:23 | INFO | pytorch_robustness_lab.train | epoch=1 batch=300 loss=0.3043 running_acc=0.9085
2026-12-13T04:03:42 | INFO | pytorch_robustness_lab.train | epoch=1 done train_loss=0.2268 train_acc=0.9315
2026-12-13T04:03:49 | INFO | pytorch_robustness_lab.train | epoch=2 batch=200 loss=0.0621 running_acc=0.9815
2026-12-13T04:04:15 | INFO | pytorch_robustness_lab.train | epoch=2 done train_loss=0.0594 train_acc=0.9822
2026-12-13T04:04:20 | INFO | pytorch_robustness_lab.experiments.baseline | experiment=baseline clean_accuracy=0.9840 epochs=2 dataset=mnist
2026-12-13T04:04:20 | INFO | pytorch_robustness_lab.cli | command=baseline done figures=['history.png']
```

A full offline smoke test of every subcommand (synthetic data, no download)
is bundled:

```console
$ examples/smoke_test.sh
```

```console
$ examples/smoke_test.sh
2026-12-13T04:45:32 | INFO | pytorch_robustness_lab.cli | rlab version=0.1.0 command=baseline dataset=synthetic seed=0 device=auto
2026-12-13T04:45:41 | INFO | pytorch_robustness_lab.experiments.baseline | experiment=baseline clean_accuracy=0.0312 epochs=1 dataset=synthetic
2026-12-13T04:46:26 | INFO | pytorch_robustness_lab.experiments.adv_train | experiment=adv-train robust_acc_at_max_eps=0.0312 baseline_acc_at_max_eps=0.0312
2026-12-13T04:47:08 | INFO | pytorch_robustness_lab.experiments.trigger_patch | experiment=trigger-patch clean_accuracy=0.1875 trigger_success=1.0000 precision=0.2727 recall=0.5625
2026-12-13T04:47:23 | INFO | pytorch_robustness_lab.experiments.transfer | experiment=transfer source_clean=0.0312 target_clean=0.1250 target_acc_fgsm_max_eps=0.0312 target_acc_pgd_max_eps=0.0312
Smoke test finished; see results-smoke/ for JSON metrics and PNG figures.
```

(The synthetic dataset exists to exercise the pipeline offline; its
accuracies are near chance by design.)

## The experiments

### `baseline` — the clean floor

```bash
rlab baseline --epochs 2
```

Trains the two-conv + two-fc CNN (no dropout, no batch normalisation) with
Adam and reports test accuracy. *For deployed models:* this number is the
headline figure vendors quote — and the one the rest of these experiments
systematically destroy.

### `fgsm` and `pgd` — evasion

```bash
rlab fgsm
rlab pgd --steps 10
```

FGSM takes one gradient-sign step of size ε; PGD takes several smaller steps
(`ε/4` by default) with a uniform random start, projecting back into the
ε-ball after each step, and is the standard strong baseline for L-infinity
attacks. Both produce accuracy-versus-ε curves. *For deployed models:* the
gap between the FGSM and PGD curves estimates how much of an observed
robustness figure is attack weakness rather than genuine safety; a model
whose accuracy collapses by ε = 0.1 will be trivially evaded in practice.

### `adv-train` — Madry-style adversarial training

```bash
rlab adv-train --adv-eps 0.3 --adv-steps 7
```

Trains a second model where every batch is replaced by PGD examples crafted
against the current weights, then plots both models' PGD curves on one chart.
*For deployed models:* robustness is bought with clean accuracy and training
cost, and it is only as good as the attack it was trained against (the
baseline-versus-adversarial curve comparison exposes robustness that only
holds against weaker attacks).

### `trigger-patch` — data-integrity attack and detection

```bash
rlab trigger-patch --fraction 0.01 --target-class 0
```

Stamps a 3×3 white patch on 1% of training images (default) and relabels
them to the target class, then reports: clean accuracy, trigger success rate
(fraction of patched test images classified as the target), and a
spectral-signature defence — Tran et al.'s method, computed **within each
class** (poisons share a relabelled class, so removing the class mean
exposes the trigger direction in the penultimate activations), flagging
twice the expected poison count and reported as precision/recall against the
known poison mask. *For deployed models:* clean accuracy says nothing about
backdoors; a model can be 99% accurate and still hand an attacker a hidden
remote switch. And as this run shows, even a textbook detection method can
miss most of the poison at realistic training budgets — treat detection as
one signal, never a gate.

### `transfer` — cross-model attacks

```bash
rlab transfer
```

Trains two independent models (different seeds for initialisation and data
order), crafts FGSM/PGD perturbations against the source, and measures the
target's accuracy on them. *For deployed models:* the transfer gap is why
black-box attacks work — an adversary who cannot query your model can attack
a locally trained substitute. Low transfer is real (but not sole) evidence of
attack-specific fragility rather than general boundary noise.

## Results (run on 2026-12-13)

Produced by `examples/run_all.sh` on a CPU-only build (torch 2.12, 2 epochs,
1000 evaluation samples, seed 0; MNIST default settings). Figures from this
run are archived under [`docs/results/2026-12-13/`](docs/results/2026-12-13/).

Accuracy versus ε (test set, 1000 samples):

| ε | FGSM | PGD (10 steps) | PGD after adv. training |
|---|---|---|---|
| 0.00 | 0.984 | 0.984 | 0.929 |
| 0.05 | 0.926 | 0.910 | 0.892 |
| 0.10 | 0.812 | 0.682 | 0.864 |
| 0.15 | 0.575 | 0.205 | 0.823 |
| 0.20 | 0.282 | 0.005 | 0.778 |
| 0.25 | 0.119 | 0.000 | 0.734 |
| 0.30 | 0.040 | 0.000 | **0.647** |

| Experiment | Key metrics |
|---|---|
| `baseline` | clean accuracy **0.984** |
| `adv-train` | robust accuracy at ε=0.3: **0.647** (baseline: 0.000), clean cost: 0.984 → 0.929 |
| `trigger-patch` (1% poison) | clean accuracy **0.989**, trigger success **1.000**, spectral detection precision 0.107 / recall 0.215 |
| `transfer` at ε=0.3 | FGSM: 0.040 on source → **0.261** on target; PGD: 0.000 → 0.013 |

![FGSM and PGD accuracy versus epsilon](docs/results/2026-12-13/fgsm_accuracy_vs_epsilon.png)
![PGD accuracy versus epsilon](docs/results/2026-12-13/pgd_accuracy_vs_epsilon.png)
![Adversarial training versus baseline](docs/results/2026-12-13/adv_train_accuracy_vs_epsilon.png)
![Backdoor impact and detection](docs/results/2026-12-13/trigger_patch_summary.png)
![Transfer of perturbations to a second model](docs/results/2026-12-13/transfer.png)

What the run shows: a 98.4%-accurate model is reduced to 0% by a
10-step PGD attack at ε=0.3 (invisible at arm's length on MNIST); FGSM,
the weaker attack, already halves accuracy by ε=0.15. Madry-style
adversarial training buys 64.7% robust accuracy at the same budget for a
5.5-point clean-accuracy cost. The backdoor experiment is the sharpest
warning: 1% of poisoned data left clean accuracy *higher* (0.989) while
giving the attacker a 100%-reliable trigger — and the spectral-signature
defence, run honestly at this short schedule, flagged only 21.5% of the
poison at 10.7% precision. Transfer is partial but real: perturbations
crafted on one model still halve the target's FGSM accuracy at ε=0.3.

*The JSON files under `results/` contain the full-precision numbers and the
exact configs that produced them.*

## Design notes

- **From-scratch attacks.** FGSM and PGD live in
  `src/pytorch_robustness_lab/attacks.py` (83 lines, no attack libraries).
  Both provably stay inside the ε-ball and the `[0, 1]` pixel range; the test
  suite checks these invariants on every attack.
- **Determinism.** Fixed seeds drive weight init, data order, PGD random
  starts and poison index selection; repeated runs with the same seed and
  CPU threads produce identical results files.
- **Configs as frozen dataclasses.** Each experiment takes one immutable
  config (`config.py`); there is no global mutable state anywhere.
- **Artefacts.** Every run writes `results/<name>/results.json` (config,
  metadata, metrics — stable key order) plus a PNG figure, so results are
  diffable in code review.
- **Logging, not printing.** Diagnostics go through `logging` with
  `key=value` structured messages; failures log the traceback and exit
  non-zero.
- **Quality gates.** `ruff check`, `ruff format --check`, `mypy --strict` and
  `pytest --cov --cov-fail-under=85` (currently 99%) run on every push, on
  Python 3.11 and 3.12. Tests never touch the network: dataset-dependent
  tests are marked `datasets` and skipped unless `--run-datasets` is given.

## Limitations — what this does *not* do

- It is a teaching and triage laboratory, **not** a defence or a
  certification tool. Nothing here makes a model safe.
- MNIST-scale models and L-infinity attacks only: no L2/L0, no adaptive
  attacks against defences, no certified robustness.
- The spectral-signature defence assumes the poison fraction is known to
  within a factor of two and that the trigger creates a detectable activation
  signature; clean-label and low-fraction poisons evade it. Precision is also
  capped near 0.5 by construction (every class is over-flagged at twice the
  expected rate), and at the default short schedule detection is weak — see
  the archived run above.
- Transfer is measured between two models of the same architecture; it does
  not substitute for a black-box threat assessment across architectures.
- Short schedules (2 epochs, 1000 evaluation samples by default): trends are
  trustworthy, absolute numbers are not benchmark-grade.
- No GPU tuning, no distributed training, no model persistence between
  experiments.

## References

- Goodfellow, Shlens & Szegedy, *Explaining and Harnessing Adversarial
  Examples* (FGSM) — <https://arxiv.org/abs/1412.6572>
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial
  Attacks* (PGD, adversarial training) — <https://arxiv.org/abs/1706.06083>
- Tran, Li & Madry, *Spectral Signatures in Backdoor Attacks* —
  <https://arxiv.org/abs/1811.03728>
- PyTorch — <https://pytorch.org>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the MIT Licence — see
[LICENSE](LICENSE).
