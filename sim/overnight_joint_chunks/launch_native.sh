#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_joint
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$root/inputs/sim_server.py"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export PYTHONPATH="$root/code:$root/actor:$root/inputs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$root"
until [[ -f inputs/vision.ready && -f inputs/sim.ready && -f inputs/packages.ready && -s locks/fixed_11.json ]];do sleep 10;done
python -u code/native_joint.py "$root" 8 >logs/native.log 2>&1
