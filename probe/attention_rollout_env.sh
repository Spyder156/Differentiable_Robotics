#!/usr/bin/env bash
# Source this file on a dedicated public-runtime worker.
set -euo pipefail
base=${ATTENTION_NATIVE_ROOT:-/workspace/attention_native}
cd "$base"
export OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR="$base/jit" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$base/cfg"
export PYTHONPATH="$base/code${PYTHONPATH:+:$PYTHONPATH}"
py=/opt/aktok_openpi_recovery/venv/bin/python
mkdir -p "$LIBERO_CONFIG_PATH" /workspace/sim
if [[ ! -e /workspace/sim/LIBERO ]]; then ln -s /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO; fi
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
