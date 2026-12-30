#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_teacher
until [[ -e /workspace/fair_reference/complete ]]; do sleep 4; done
while pgrep -f '^/opt/aktok_openpi_recovery/venv/bin/python -u openpi_worker.py' >/dev/null; do sleep 3; done
base=/opt/aktok_openpi_recovery
export OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$base/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_reference/libero_cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$base/venv/bin/python" -u collect.py

