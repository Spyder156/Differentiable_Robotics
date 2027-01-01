#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/native/weight_code:$PWD/code"
python -u native/weight_code/native_weight_handoff.py
for attempt in 1 2 3 4 5; do
  if python -u native/weight_code/native_run.py --manifest weight_panels.json --extra disabled_extra.json --marker weight_external.complete --width 2 --batch-width 8 --port 31938 --exit-when-complete; then exit 0; fi
  sleep 8
done
exit 1
