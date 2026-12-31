#!/usr/bin/env bash
set -euo pipefail
cd /workspace/care_motor/direction_code
export PYTHONPATH="$PWD:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR=/workspace/care_motor/jit XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
py=/opt/aktok_openpi_recovery/venv/bin/python
until [[ -f ../fit.complete ]];do sleep 8;done
"$py" -u direction_fit.py
until [[ -f ../foundation/native.complete ]];do sleep 8;done
exec "$py" -u direction_native.py
