#!/usr/bin/env bash
set -euo pipefail
root=$1;mode=$2
cd "$root";export PYTHONPATH="$root/motor:$root/actor_runtime"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER="$root/inputs/sim_server.py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8>"$root/canonical_${mode}.mutex";flock -n 8 || exit 0
python motor/canonical_batch.py register "$root"
for arm in ordered static;do python -u motor/canonical_batch.py certify "$root" --arm "$arm";done
if [[ "$mode" == fp32 ]];then until [[ -s motor.complete ]];do sleep 20;done;fi
for seed in 11 22 33;do
 for arm in ordered static;do
  if [[ "$mode" == bf16 ]];then
   until [[ -s "$arm/models/${arm}_${seed}.json" && -x /workspace/sim/venv/bin/python ]];do sleep 15;done
   mark="$arm/locks/${arm}_${seed}.complete"
  else mark="camera_precision/$arm/locks/${arm}_fp32_${seed}.complete";fi
  if [[ ! -f "$mark" ]];then python -u motor/canonical_batch.py native "$root" --arm "$arm" --seed "$seed" --mode "$mode" --width "${MOTOR_ENVS:-8}";fi
  if [[ "$mode" == bf16 ]];then python motor/score_motor.py "$root" --partial;fi
 done
done
if [[ "$mode" == bf16 ]];then python motor/score_motor.py "$root";else python motor/precision_score.py "$root";fi
