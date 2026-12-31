#!/usr/bin/env bash
set -euo pipefail
cd /workspace/care_motor
until [[ -f all.complete ]];do sleep 15;done
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for i in 0 1;do /opt/aktok_recovery_sim/venv/bin/python -u stages.py "$i" 2 >stage"$i".log 2>&1 & pids+=("$!");done
for pid in "${pids[@]}";do wait "$pid";done
touch stages/complete
