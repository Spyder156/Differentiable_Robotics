#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 128 512 2048; do
    printf -v budget '%06d' "$n"
    for arm in native native_return geometry_return; do
        until [[ -s native/trials/$arm/step$budget/verified.json ]]; do
            [[ ! -e stop_new_work ]] || exit 75
            sleep 15
        done
    done
done
deadline=$(python -c 'import json; print(int(json.load(open("code/billing_clock.json"))["deadline_epoch"]))')
if (( $(date +%s) > deadline - 5400 )); then echo "Less than 45 minutes remain before the drain; timing control unenrolled from execution."; exit 0; fi
bash code/job.sh eval flock -x activity/gpu.lock venv/bin/python -u code/held.py score --arm geometry_return --step 2048 --timing-control --port 33210
