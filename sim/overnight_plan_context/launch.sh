#!/usr/bin/env bash
set -euo pipefail
base=/workspace/overnight_joint
root="$base/plan_context"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt
export BASE_SIM_SERVER="$base/inputs/sim_server.py"
export PYTHONPATH="$root/code:$base/code:$base/actor:$base/inputs"
cd "$root"
case "${1:?mode}" in
 register)
   python -u code/plan_register.py "$root";;
 fit)
   until [[ -s "$base/strong_fit.complete" && -s "$base/seconds/fit.complete" ]];do sleep 15;done
   flock -n "$root/.fit.mutex" python -u code/fit.py "$root" >logs/fit.log 2>&1;;
 native)
   until [[ -s "$base/seconds/native.complete" && -s "$root/fit.complete.json" ]];do sleep 15;done
   flock -n "$root/.native.mutex" python -u code/deploy.py "$root" --lanes 8 >logs/native.log 2>&1
   python -u code/score.py "$root" >logs/verify.log 2>&1;;
 *) exit 2;;
esac

