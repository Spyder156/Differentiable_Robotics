#!/usr/bin/env bash
set -euo pipefail
root=$1
operation=$2
cd "$root"
export PYTHONPATH="$root/motor:$root/actor_runtime"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER="$root/inputs/sim_server.py"
exec 8>"$root/motor_${operation}.mutex"
flock -n 8 || exit 0
for arm in ordered static;do mkdir -p "$root/$arm"/{models,native,locks,logs};done
python "$root/motor/design.py" "$root"
until [[ -f "$root/ordered/features.ready" && -f "$root/static/features.ready" ]];do sleep 30;done
for seed in 11 22 33;do
 for arm in ordered static;do
  if [[ "$operation" == fit ]];then
   python -u "$root/motor/train_motor.py" "$root" "$arm" "$seed"
  elif [[ "$operation" == native ]];then
   until [[ -s "$root/$arm/models/${arm}_${seed}.json" && -x /workspace/sim/venv/bin/python ]];do sleep 20;done
   if [[ ! -f "$root/$arm/locks/${arm}_${seed}.complete" ]];then
    python -u "$root/motor/deploy_motor.py" native "$root" "$arm" --seed "$seed" --width "${MOTOR_ENVS:-8}" --port "${MOTOR_PORT:-22740}"
   fi
   python -u "$root/motor/score_motor.py" "$root" --partial
  else exit 2;fi
 done
done
if [[ "$operation" == fit ]];then touch "$root/motor_fit.complete";else python -u "$root/motor/score_motor.py" "$root";fi
