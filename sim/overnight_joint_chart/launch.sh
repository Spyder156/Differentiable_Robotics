#!/usr/bin/env bash
set -euo pipefail
parent=/workspace/overnight_joint
study="$parent/joint_chart"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt
export BASE_SIM_SERVER="$parent/inputs/sim_server.py"
export PYTHONPATH="$study/code:$parent/code:$parent/actor:$parent/inputs"
cd "$study"
case "${1:?stage}" in
  fit)
    python -u code/run.py "$study" register
    python -u code/run.py "$study" fit >logs/fit.log 2>&1
    python -u code/run.py "$study" audit >logs/gradient.log 2>&1;;
  native)
    until test -s strong_fit.complete && test -s /workspace/clock_transfer/native.complete; do sleep 10; done
    python -u code/run.py "$study" native >logs/native.log 2>&1;;
esac
