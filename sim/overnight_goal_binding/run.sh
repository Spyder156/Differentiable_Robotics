#!/usr/bin/env bash
set -euo pipefail
export CROSSED_GOAL_ROOT=/workspace/crossed_goal
root="$CROSSED_GOAL_ROOT"
export PYTHONPATH="$root/goal_code:$root/code:$root/actor:$root/inputs"
export BASE_SIM_SERVER="$root/inputs/sim_server.py" INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
cd "$root"
until [[ -f staged.ready && -f /workspace/regional_actor/native.complete ]];do sleep 5;done
python -u goal_code/design.py "$root"
python -u goal_code/rollout.py "$root" 8
python -u goal_code/score.py "$root/goals"
