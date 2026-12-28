#!/usr/bin/env bash
set -euo pipefail
r=/workspace/physical_time;cd "$r"
export PYTHONPATH="$r/code:$r/legacy/code:$r/actor:$r/inputs" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$r/inputs/sim_server.py" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
python -u code/positional_clock.py "$r" prepare
until [[ -f native_0.complete && -f native_1.complete ]];do sleep 15;done
python -u code/positional_clock.py "$r" native
