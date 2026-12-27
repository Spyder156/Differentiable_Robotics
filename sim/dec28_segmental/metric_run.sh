#!/bin/bash
set -eu
cd /tmp/aktok28-segmental
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2
export PYTHONPATH=/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/aktok/grasp_branch/code
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python code/metric_native.py results/metric register /dev/shm/dec27_repr code code/sim_server.py
while ! test -s results/native.complete;do sleep 10;done
python -u code/metric_native.py results/metric "$1" /dev/shm/dec27_repr code code/sim_server.py
