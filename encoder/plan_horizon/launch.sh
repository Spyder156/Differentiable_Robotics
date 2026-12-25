#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/multichunk
official="$base/foundation"
cd "$base/plan_native_long"
exec 8>launch.mutex
flock -n 8 || exit 0
while [[ ! -s "$base/full_transfer/outcomes.json" || ! -s heads/lock.json ]]; do sleep 15; done
flock -x "$base/full_transfer/launch.mutex" true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
pid=
trap 'if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi' EXIT
for panel in plan_native_long plan_native_new; do
    root="$base/$panel"
    export PYTHONPATH="$root/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
    sock="/tmp/aktok_kinematic_${panel}_$$.sock"
    env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" > "$root/logs/motor.log" 2>&1 &
    pid=$!
    until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
    python -u "$root/code/native.py" "$root" "$official" "$sock"
    wait "$pid";pid=
    date -u > "$root/complete"
done
