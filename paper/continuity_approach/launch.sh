#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf LIBERO_CONFIG_PATH=/workspace/sim/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export USE_LANG=1 TASK_EMB=0
export PYTHONPATH=/tmp/continuity_approach/code:/tmp/continuity_grip/code:/workspace/aktok/dec29_path_actor/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim
cd /tmp/continuity_approach
until test -s /tmp/continuity_grip/COMPLETE; do sleep 5; done
if ! test -s reference.json; then /workspace/sim/venv/bin/python -u code/reference.py > logs/reference.log 2>&1; fi
exec python -u code/native.py > logs/native.log 2>&1
