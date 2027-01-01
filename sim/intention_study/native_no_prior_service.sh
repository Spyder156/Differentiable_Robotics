#!/usr/bin/env bash
set -euo pipefail
cd /workspace/intention_study
export PYTHONPATH="$PWD/native/no_prior/code:$PWD/code" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while [[ ! -s no_prior/selected.json || ( ! -s native/direct.complete && ! -s native/no_prior/headroom_release.json ) ]]; do sleep 10; done
for trial in 1 2 3 4 5; do
  if python -u native/no_prior/code/native_no_prior.py --slot "$1" --width 2 --port "$((31934+$1))"; then exit 0; fi
  sleep 8
done
exit 1
