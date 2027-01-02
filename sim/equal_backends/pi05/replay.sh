#!/usr/bin/env bash
set -euo pipefail
cd /workspace/full_pi_pilot
cap=${1:-8}
case "$cap" in 8|32|128|512|2048) ;; *) exit 2;; esac
for mode in stock turn; do
    [[ -s "outputs/$mode/step$(printf '%06d' "$cap")/receipt.json" ]] || exit 3
done
exec 7>>"activity/replay_$cap.lock"
flock -n 7 || exit 0
export PYTHONPATH="$PWD/code/actor:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
for mode in stock turn; do
    if [[ ! -s "outputs/replay/${mode}_$(printf '%06d' "$cap").json" ]]; then
        bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/actor/train.py --mode "$mode" --caps "$cap" --replay-only
    fi
done
