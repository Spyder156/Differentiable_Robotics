#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/allocation60/code:$PWD/queue_clock/qualified/code:$PWD/code"
for try in 1 2 3 4; do
  if python -u allocation60/code/allocation60_run.py "$1" "$2"; then exit 0; fi
  sleep 5
done
exit 1
