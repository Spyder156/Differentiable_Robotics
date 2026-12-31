#!/usr/bin/env bash
set -euo pipefail
cd /workspace/care_motor
until [[ -f direction/native.complete ]];do sleep 8;done
export PYTHONPATH="$PWD:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=/workspace/care_motor/jit XLA_PYTHON_CLIENT_PREALLOCATE=false
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
py=/opt/aktok_openpi_recovery/venv/bin/python
if [[ ! -f consequence/validation.complete ]];then "$py" -u consequence.py source;fi
if [[ ! -f consequence/weights_lock.json ]];then "$py" -u consequence_gate.py consequence;fi
"$py" -u consequence.py test
