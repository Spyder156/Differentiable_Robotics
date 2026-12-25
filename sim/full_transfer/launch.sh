#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/full_transfer
official=/workspace/aktok/multichunk/foundation
cd "$root"
mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
while [[ ! -s heads/lock.json || ! -e "$official/cross_device_ready.json" || ! -e ../native/worker_b/full-anchor.complete ]]; do sleep 15; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$root/../code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_all_novel_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" > logs/motor.log 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$worker"; sleep 2; done
python -u code/native.py "$root" "$official" "$sock" --port 17800
wait "$worker"
python -u code/score.py "$root"
