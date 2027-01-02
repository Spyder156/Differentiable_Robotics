#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
mode=$1; rung=$2
case "$mode" in stock|turn) ;; *) exit 2;; esac
case "$rung" in 128|512|2048) ;; *) exit 2;; esac
[[ -s runtime.json && -s source/verified.json ]]
export PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
mkdir -p activity logs/bench
exec 7>>"activity/fit_${mode}_${rung}.lock"
flock -n 7 || exit 0
venv/bin/python -c 'import hashlib,json;from pathlib import Path as P; h=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest(); r=json.loads(P("source/verified.json").read_text()); assert len(r["episodes"])==960 and h("registry/episodes.json")==h("source/episodes.json")==r["manifest_sha256"] and h("registry/registration.json")=="7c07382b0879575784a6cc9fe3ae8dd66e1c09aff38a0f82c0106dcb49acadbb"'
target="outputs/$mode/step$(printf '%06d' "$rung")/receipt.json"
if [[ ! -s "$target" ]]; then
    bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/train_entry.py --root "$PWD" --mode "$mode" --caps "$rung" --save-resume
fi
if [[ "$mode" == stock ]]; then venv/bin/python code/bench/package.py "$rung"; fi
