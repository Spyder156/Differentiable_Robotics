#!/usr/bin/env bash
set -euo pipefail
root=$1
cd "$root"
export PYTHONPATH="$root/motor:$root/actor_runtime"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER="$root/inputs/sim_server.py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8>"$root/camera_precision.mutex";flock -n 8 || exit 0
python motor/precision_native.py register "$root"
until [[ -s motor.complete ]];do sleep 20;done
for seed in 11 22 33;do
 for arm in ordered static;do
  if [[ ! -f "camera_precision/$arm/locks/${arm}_fp32_${seed}.complete" ]];then
   python -u motor/precision_native.py deploy "$root" --arm "$arm" --seed "$seed" --width 8
  fi
 done
done
python -u motor/precision_score.py "$root"
