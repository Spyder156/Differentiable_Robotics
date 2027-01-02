#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The bootstrap marker is created by touch. Both scientific qualification receipts
# carry content, so an empty or unrelated runtime marker cannot release the roster.
until [[ -e public.ready && -s native/sanity/verified.json && -s native/paired_reset.ready ]]; do
    [[ ! -e stop_new_work ]] || exit 75
    sleep 5
done
python - <<'CHECK'
import json
q=json.load(open("native/sanity/verified.json"))
p=json.load(open("native/paired_reset.ready"))
assert q["goal"] and q["expected_goal"] and q["actual_steps"]==q["expected_steps"]==78
assert p["qualified"] and p["source_test_cases"]==5 and p["independent_engines"]==2
CHECK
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
