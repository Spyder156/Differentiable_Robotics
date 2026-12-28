#!/usr/bin/env bash
set -euo pipefail
cd /workspace/dec28_recovery
until test -e /workspace/dec28/sim_ready; do sleep 3; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for j in 0 1 2 3; do /workspace/sim/venv/bin/python -u code/calibration.py . "$j" 4 >"logs/calibration$j.log" 2>&1 & done
wait
n=$(find calibration -name '*.npz' | wc -l)
[ "$n" -eq 26 ]
until test -e /workspace/dec28/python_ready; do sleep 3; done
python -u code/vision.py . >logs/vision.log 2>&1
date -u >locator.complete
