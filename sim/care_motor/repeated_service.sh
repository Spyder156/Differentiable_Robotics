#!/usr/bin/env bash
set -euo pipefail
cd /workspace/care_motor/repeated_code
until [[ -f ../consequence/test.complete ]];do sleep 8;done
export PYTHONPATH="$PWD:/workspace/care_motor:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=/workspace/care_motor/jit XLA_PYTHON_CLIENT_PREALLOCATE=false
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
# The primary creates the completion marker prior to closing the four simulator clients.
while ss -ltn | grep -q ':3097[0-3] ';do sleep 2;done
exec /opt/aktok_openpi_recovery/venv/bin/python -u consequence.py repeat
