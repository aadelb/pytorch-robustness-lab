#!/usr/bin/env bash
# Run every rlab experiment on MNIST with the default short schedules.
# Total wall time is roughly 20-40 minutes on a modern laptop CPU.
# Results land under results/<experiment>/ as JSON + PNG.
set -euo pipefail

rlab baseline
rlab fgsm
rlab pgd
rlab adv-train
rlab trigger-patch
rlab transfer

echo "All experiments finished; see results/ for JSON metrics and PNG figures."
