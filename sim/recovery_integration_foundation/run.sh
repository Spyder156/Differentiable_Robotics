#!/usr/bin/env bash
set -euo pipefail
base=/opt/aktok_openpi_recovery
code=/workspace/mechanism/pi_code
work="/workspace/mechanism/${1:-foundation}"
mkdir -p "$work/results"
until [[ -s "$base/assets_verified" && -e "$base/staged" && -e /workspace/mechanism/sim.ready ]]; do sleep 3; done
cd "$work"
export OPENPI_DATA_HOME="$base/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$base/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export RECOVERY_INTEGRATION="$work" ACQUISITION_ROOT="$work/reference"
export PI_RECOVERY_SOCKET="/tmp/aktok_recovery_pi_$$.sock"
"$base/venv/bin/python" -u "$code/openpi_worker.py" --root "$base" --socket "$PI_RECOVERY_SOCKET" > "$work/model.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$PI_RECOVERY_SOCKET" ]]; do kill -0 "$pid"; sleep 2; done
export PYTHONPATH="$code:$work/reference/code:/workspace/sim"
/workspace/sim/venv/bin/python -u "$code/rollouts.py" > "$work/rollouts.log" 2>&1
wait "$pid"
