#!/bin/bash
set -eu
cd /workspace/dec28/clock/options
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH=/workspace/dec28/clock/encoder/code:/workspace/aktok/multichunk/foundation/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim:/workspace/sim/LIBERO
exec python -u code/deploy.py . /workspace/dec28/options_data /workspace/aktok/multichunk/foundation/code/sim_server.py "$1"
