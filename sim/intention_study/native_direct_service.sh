#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export PYTHONPATH="$PWD/native/direct_code:$PWD/code" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u native/direct_code/native_direct_gate.py
for try in $(seq 1 5); do
  if python -u native/direct_code/native_run.py --manifest direct_panels.json --extra disabled_extra.json --marker direct.complete --width 2 --port 31930 --exit-when-complete; then exit 0; fi
  sleep 5
done
exit 1
