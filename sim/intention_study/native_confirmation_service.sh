#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export PYTHONPATH="$PWD/native/no_prior_confirmation/code:$PWD/code" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while [[ ! -s native/direct.complete || ! -s no_prior/selected.json ]]; do sleep 15; done
for attempt in 1 2 3 4 5; do
  if python -u native/no_prior_confirmation/code/native_no_prior.py --cohort no_prior_confirmation --slot "$1" --width 2 --port "$((31938+$1))"; then exit 0; fi
  sleep 10
done
exit 1
