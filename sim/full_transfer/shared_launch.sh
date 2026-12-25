#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/shared_prefix
official=/workspace/aktok/multichunk/foundation
cd "$root";mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$root/../code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_shared_prefix_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >logs/motor.log 2>&1 &
p=$!
trap 'kill "$p" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$p";sleep 2;done
python -u code/shared_prefix.py "$root" "$official" "$sock"
wait "$p"
date -u > wave.complete
