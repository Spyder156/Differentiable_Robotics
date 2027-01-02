#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [[ -s /workspace/mechanism/public.ready ]]; do sleep 5; done
if [[ ! -s native/sanity/verified.json ]]; then
    /opt/aktok_recovery_sim/venv/bin/python code/held.py qualify --port 33210
fi
for step in 128 512 2048; do
  for arm in native native_return geometry_return; do
    printf -v budget '%06d' "$step"
    while ! [[ -s outputs/$arm/step$budget/receipt.json ]]; do
      [[ ! -e stop_new_work ]] || exit 75
      sleep 6
    done
    if [[ ! -s native/trials/$arm/step$budget/verified.json ]]; then
      bash code/job.sh eval flock -x activity/gpu.lock venv/bin/python -u code/held.py score --step "$step" --arm "$arm" --port 33210
    fi
  done
done
