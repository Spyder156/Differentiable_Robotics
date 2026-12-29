#!/usr/bin/env bash
set -euo pipefail
root=$1; arm=$2; lane=$3
cd "$root"; mkdir -p "outputs/$arm"/{models,locks,logs,native}
export PYTHONPATH="$root/code:$root/actor_runtime:$root/code/actor_runtime"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER="$root/inputs/sim_server.py"
exec 9>"outputs/$arm/$lane.mutex";flock -n 9 || exit 0
until [[ -e "source/$arm/features.ready" || -e "source/$arm/ready" || -e "source/data/$arm/features.ready" ]];do sleep 10;done
for seed in 11 22 33;do
 for view in repeat dual;do
  if [[ "$lane" == fit ]];then python -u code/motor_fit.py "$root" "$arm" "$view" "$seed"
  else
    until [[ -s "outputs/$arm/models/${view}_${seed}.json" && -x /workspace/sim/venv/bin/python ]];do sleep 10;done
    if [[ ! -s "outputs/$arm/locks/${view}_${seed}.complete" ]];then
      python -u code/native_dual.py "$root" "$arm" "$view" "$seed" --width "${DUAL_WIDTH:-8}" --port 23320
    fi
    python code/score_dual.py "$root" "$arm" --partial
  fi
 done
done
if [[ "$lane" == fit ]];then date -u > "outputs/$arm/fit.complete";else python code/score_dual.py "$root" "$arm";fi
