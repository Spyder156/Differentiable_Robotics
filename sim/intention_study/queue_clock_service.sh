#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/queue_clock/qualified/code:$PWD/code"
for attempt in 1 2 3 4; do
  if python -u queue_clock/qualified/code/queue_clock_run.py "$1" "$2"; then exit 0; fi
  sleep 6
done
exit 1
