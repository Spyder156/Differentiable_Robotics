#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/queue_clock/qualified/held_code:$PWD/code"
for attempt in 1 2 3 4; do
 if [[ "$1" == shadow ]]; then
    if python -u queue_clock/qualified/held_code/queue_clock_shadow.py; then exit 0; fi
 else
    if python -u queue_clock/qualified/held_code/queue_clock_run.py held 31930; then exit 0; fi
 fi
 sleep 8
done
exit 1
