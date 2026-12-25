#!/usr/bin/env bash
set -euo pipefail
shard="$1"
base=/workspace/aktok/multichunk;root="$base/static_cadence";official="$base/foundation"
cd "$root";mkdir -p logs
exec 8>"shard-$shard.mutex"
flock -n 8 || exit 0
while [[ ! -s "$official/native_secondary_released.json" || ! -s "$root/reference.json" ]]; do sleep 10; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
socket="/tmp/aktok_static_${shard}_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$socket" >"logs/motor-$shard.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$socket" ]]; do kill -0 "$pid";sleep 2;done
python -u code/run.py "$root" "$official" "$shard" "$socket"
wait "$pid"
date -u > "shard-$shard.complete"
