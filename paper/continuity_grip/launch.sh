#!/bin/bash
set -euo pipefail
R=/tmp/continuity_grip
export HF_HOME=/workspace/aktok/hf
export LIBERO_CONFIG_PATH=/workspace/sim/cfg
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=3
export PYTHONPATH="$R/code:/workspace/aktok/dec29_path_actor/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
cd "$R"
exec python -u code/live.py
