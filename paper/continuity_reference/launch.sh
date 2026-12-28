#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf LIBERO_CONFIG_PATH=/workspace/sim/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export USE_LANG=1 TASK_EMB=0
export PYTHONPATH=/tmp/continuity_reference/code:/tmp/continuity_grip/code:/workspace/aktok/dec29_path_actor/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim
cd /tmp/continuity_reference
until test -s validation.json; do sleep 4; done
exec python -u code/native.py > logs/native.log 2>&1
