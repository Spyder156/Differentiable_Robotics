#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
study="$root/reference5"
previous=/workspace/aktok/multichunk/unseen_instructions
cd "$study"
if [ -s complete ]; then exit 0; fi
exec 8>>run.mutex
flock -n 8 || exit 0
export PYTHONPATH="$root/code:$root/../code:/workspace/encoder:/workspace/sim"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENPI_DATA_HOME="$root/assets/openpi-cache"
export JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
python upstream_reference.py --root "$root" --seal
while [ ! -s "$previous/outcomes.json" ]; do sleep 20; done
exec 9>>"$previous/run.mutex"
flock -x 9
test -f "$root/native/wave2/complete"
sock="/tmp/aktok_upstream5_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$root/code/openpi_worker.py" --root "$root" --socket "$sock" >worker.log 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$worker"; sleep 2; done
python -u upstream_reference.py --root "$root" --socket "$sock"
wait "$worker"
date -u +"%FT%TZ" >complete.part
mv complete.part complete
