#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
step=$1
arm=$2
case "$step" in 128|512|2048) ;; *) exit 2;; esac
case "$arm" in native|native_return|geometry_return) ;; *) exit 2;; esac
if [[ -e activity/baseline_only && "$arm" != native ]]; then exit 75; fi
printf -v budget '%06d' "$step"
target="native/trials/$arm/step$budget"
exec 8>"activity/held_${arm}_${step}.lock"
flock -x 8
if [[ -s "$target/verified.json" || -s "$target/incomplete.json" ]]; then exit 0; fi
until [[ -s "outputs/$arm/step$budget/receipt.json" ]]; do
    [[ ! -e stop_new_work ]] || exit 75
    sleep 10
done
if [[ "$arm" != native && "$step" == 128 ]]; then
    until [[ -s return_evidence/common_mask128/released.json ]]; do
        [[ ! -e stop_new_work ]] || exit 75
        sleep 10
    done
    if [[ "$arm" == native_return ]]; then
        old=8113848b7324604d5a33c27ef02d391bb5915fe0fde584143b8c6c6f20033ca2
        test "$(sha256sum outputs/native_return/step000128/receipt.json | cut -d' ' -f1)" != "$old"
    fi
fi
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash code/job.sh eval flock -x activity/gpu.lock venv/bin/python -u code/held.py score --step "$step" --arm "$arm" --port 33210
