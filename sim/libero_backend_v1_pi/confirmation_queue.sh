#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
until [[ -s native/timing_trials/geometry_return_at_fixed5/step002048/verified.json &&
         -s outputs/geometry_attention/step002048/receipt.json ]]; do
    [[ ! -e stop_new_work ]] || exit 75
    sleep 15
done
deadline=$(python -c 'import json; print(int(json.load(open("code/billing_clock.json"))["deadline_epoch"]))')
if (( $(date +%s) > deadline - 6600 )); then echo "Insufficient time to open the complete independently registered paired cohort."; exit 0; fi
for arm in geometry_return geometry_attention; do
    if [[ ! -s native/confirmation_trials/$arm/step002048/verified.json ]]; then
        bash code/job.sh eval flock -x activity/gpu.lock venv/bin/python -u code/held.py score --arm "$arm" --step 2048 --confirmation --port 33210
    fi
done
