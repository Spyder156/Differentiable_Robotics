#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
cd "$root"
if [ -e native/wave2/complete ]; then exit 0; fi
exec 8>run.lock
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME="$root/assets/openpi-cache"
export JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
test -f assets/download.complete
while [ "$(find ../native/test -path '*/shadow_*/rows/*.json' | wc -l)" -lt 540 ]; do sleep 15; done
python code/protocol.py "$root"
sock="/tmp/aktok_pi05_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$root/code/openpi_worker.py" --root "$root" --socket "$sock" >worker.log 2>&1 &
worker_pid=$!
trap 'kill "$worker_pid" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$worker_pid"; sleep 2; done
export PYTHONPATH="$root/code:$root/../code:/workspace/encoder:/workspace/sim"
python -u code/native.py --root "$root" --socket "$sock"
wait "$worker_pid"
