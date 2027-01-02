#!/usr/bin/env bash
set -euo pipefail
cd /workspace/full_pi_pilot
export OPENPI_DATA_HOME="$PWD/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/code/actor:$PWD/code"
mkdir -p activity native/trials
while ! [[ -e native/sanity/verified.json ]]; do sleep 6; done
for step in "$@"; do
  printf -v budget '%06d' "$step"
  for mode in stock turn; do
    snapshot="$PWD/outputs/$mode/step$budget"; wh="native/trials/$mode/step$budget"
    while ! [[ -s "$snapshot/receipt.json" ]]; do
      if [[ -e stop_new_work ]]; then exit 75; fi
      sleep 8
    done
    if ! [[ -s "$wh/verified.json" ]]; then
      bash code/job.sh eval flock -x activity/gpu.lock "$PWD/venv/bin/python" -u code/native.py score --snapshot "$snapshot" --port 33111
    fi
  done
done
