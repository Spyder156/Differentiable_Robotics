#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
exec 6>>activity/paired_benchmark_curriculum.lock
flock -n 6 || exit 0
for rung in 128 512 2048; do
    tag=$(printf 'step%06d' "$rung")
    if [[ -s "return_evidence/common_masks/$tag/released.json" ]]; then continue; fi
    for mode in stock turn; do
        bash code/bench/fit.sh "$mode" "$rung" >>"logs/bench/$mode$rung.log" 2>&1
    done
    bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/paired_source.py "$rung" >>"logs/bench/paired_$rung.log" 2>&1
done
