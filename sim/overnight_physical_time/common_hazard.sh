#!/usr/bin/env bash
set -euo pipefail
r=/workspace/physical_time;cd "$r"
export PYTHONPATH="$r/code:$r/legacy/code:$r/actor:$r/inputs" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$r/inputs/sim_server.py" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
python code/common_hazard.py "$r" register
until [[ -f fit.complete ]];do sleep 20;done
python code/common_hazard.py "$r" register
[[ -f common_hazards/locked ]]
until [[ -f clock_only/native.complete ]];do sleep 10;done
python -u code/common_hazard.py "$r" 0 >common_hazards/logs/lane0.log 2>&1 &
p0=$!
python -u code/common_hazard.py "$r" 1 >common_hazards/logs/lane1.log 2>&1 &
p1=$!
wait "$p0";wait "$p1"
python -u code/score_common.py "$r"
