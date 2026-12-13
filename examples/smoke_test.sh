#!/usr/bin/env bash
# Offline smoke test: every subcommand on the synthetic dataset, ~1 minute CPU.
# Useful to check an installation without downloading MNIST; outputs are kept
# separate from real results (override the directory with RLAB_OUT_DIR).
set -euo pipefail

OUT_DIR="${RLAB_OUT_DIR:-results-smoke}"
COMMON="--dataset synthetic --epochs 1 --batch-size 16 --eval-samples 32 \
  --synthetic-train-samples 64 --synthetic-test-samples 32 --log-every 2"

rlab baseline $COMMON --out-dir "$OUT_DIR"
rlab fgsm $COMMON --out-dir "$OUT_DIR" --epsilons 0 0.1
rlab pgd $COMMON --out-dir "$OUT_DIR" --epsilons 0 0.1 --steps 2
rlab adv-train $COMMON --out-dir "$OUT_DIR" --epsilons 0 0.1 --adv-eps 0.1 --adv-steps 2
rlab trigger-patch $COMMON --out-dir "$OUT_DIR" --fraction 0.25 --target-class 3
rlab transfer $COMMON --out-dir "$OUT_DIR" --epsilons 0 0.1 --steps 2

echo "Smoke test finished; see $OUT_DIR/ for JSON metrics and PNG figures."
