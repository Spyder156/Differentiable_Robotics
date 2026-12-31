#!/usr/bin/env bash
set -euo pipefail
cd /workspace/attention_inertia
test -e fits_complete.json
test -e /workspace/mechanism/public.ready
test -e /opt/aktok_openpi_recovery/staged
export OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR="$PWD/jit" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBERO_CONFIG_PATH="$PWD/libero_cfg" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$PWD:/workspace/attention_native/code:/opt/aktok_recovery_sim/LIBERO"
mkdir -p "$LIBERO_CONFIG_PATH"
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat >"$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
[[ ! -S motor.sock ]]
/opt/aktok_openpi_recovery/venv/bin/python -u /workspace/attention_native/code/openpi_worker.py --root /opt/aktok_openpi_recovery --socket "$PWD/motor.sock" >official.log 2>&1 &
motor=$!
trap 'kill "$motor" 2>/dev/null || true' EXIT
until [[ -S motor.sock ]]; do kill -0 "$motor";sleep 3;done
/opt/inertia-attention/bin/python -u native.py
wait "$motor"
