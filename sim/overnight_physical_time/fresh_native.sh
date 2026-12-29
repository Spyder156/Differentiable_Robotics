#!/usr/bin/env bash
set -euo pipefail
r=/workspace/physical_time;cd "$r"
export PYTHONPATH="$r/code:$r/legacy/code:$r/actor:$r/inputs" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$r/inputs/sim_server.py" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
python code/fresh_native.py "$r" register
until [[ -f common_hazards/lane_0.complete && -f common_hazards/lane_1.complete ]];do sleep 10;done
python -u code/fresh_native.py "$r" 0 >fresh_replication/logs/lane0.log 2>&1 &
p0=$!
python -u code/fresh_native.py "$r" 1 >fresh_replication/logs/lane1.log 2>&1 &
p1=$!
wait "$p0"; wait "$p1"
python -u code/score_fresh.py "$r"
