#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/native/return_code:$PWD/code"
until [[ -s native/parallel_assignment.json && -s return/models/return_pg_11.json && -s return/models/return_bc_11.json ]]; do sleep 15; done
until [[ $(find native/digests/prior_* -name '*.json' 2>/dev/null | wc -l) -eq 96 ]]; do sleep 15; done
for attempt in 1 2 3 4 5; do
  if python -u native/return_code/native_run.py --manifest return_external.json --extra disabled_extra.json --marker return_external.complete --width 2 --batch-width 8 --port 31936 --exit-when-complete; then exit 0; fi
  sleep 8
done
exit 1
