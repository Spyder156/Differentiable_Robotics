#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
arm=$1; rung=$2
case "$arm" in native_return|geometry_return) ;; *) exit 2;; esac
case "$rung" in 128|512|2048) ;; *) exit 2;; esac
export FULL_PI_ROOT="$PWD" PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
mkdir -p activity
exec 7>>"activity/source_${arm}_${rung}.lock"
flock -n 7 || exit 0
if [[ -s "outputs/$arm/step$(printf '%06d' "$rung")/receipt.json" ]];then exit 0;fi
[[ -s native/sanity/verified.json && -e public.ready ]]
until [[ -e native/paired_reset.ready ]];do [[ ! -e stop_new_work ]] || exit 75; sleep 5; done
bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/source_entry.py "$arm" "$rung" --port 33220
