#!/usr/bin/env bash
set -euo pipefail
r=/workspace/full_pi_pilot
cd "$r"
mode=$1
shift
last=${!#}
case "$mode" in stock|turn|fixed|direct) ;; *) exit 2;;esac
for v in "$@";do case "$v" in 8|32|128|512|2048) ;; *) exit 2;;esac;done
mkdir -p activity logs/actor
exec 7>>"activity/${mode}_${last}.lock"
flock -n 7 || exit 0
[[ ! -s "outputs/$mode/step$(printf '%06d' "$last")/receipt.json" ]] || exit 0
export PYTHONPATH="$r/code/actor:$r/release/src:$r/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="$r/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
exec bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/actor/train.py --mode "$mode" --caps "$@" --save-resume
