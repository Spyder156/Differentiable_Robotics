#!/bin/bash
set -eu
cd /tmp/aktok28-segmental
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 PYTHONPATH=/workspace/aktok/multichunk/code:/workspace/encoder OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python code/execution_native.py results/execution /dev/shm/dec27_repr code code/sim_server.py register
# Reuse the two completed simulation slots on the existing user work pod.
while ! test -s results/metric/inertia.complete || ! test -s results/metric/raw.complete;do sleep 12;done
python -u code/execution_native.py results/execution /dev/shm/dec27_repr code code/sim_server.py "$1"
