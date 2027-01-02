#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
exec 7>>activity/cost_followup.lock
flock -n 7 || exit 0
until [[ -s native/confirmation_trials/geometry_return/step002048/verified.json &&
         -s native/confirmation_trials/geometry_attention/step002048/verified.json ]];do
    [[ ! -e stop_new_work ]] || exit 75
    sleep 20
done
venv/bin/python code/bench/cost_match.py admit
bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/cost_match.py train
bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/cost_match.py source
bash code/job.sh eval flock -x activity/gpu.lock venv/bin/python -u code/held.py score \
    --arm native_cost_return --step 2048 --cost-control --port 33210
