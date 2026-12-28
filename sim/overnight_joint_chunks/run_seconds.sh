#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_joint
cd "$root"
export PYTHONPATH="$root/code:$root/actor:$root/inputs" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$root/inputs/sim_server.py"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
mkdir -p seconds/{logs,native,models,locks}
for dir in inputs data;do [[ -e seconds/$dir ]] || ln -s ../$dir seconds/$dir;done
case "${1:?stage}" in
 train)
    until [[ -s strong_fit.complete ]];do sleep 12;done
    python -u code/fit_joint.py "$root/seconds" --measured >seconds/logs/train.log 2>&1;;
 native)
    until [[ -s strong_native.complete && -s seconds/fit.complete ]];do sleep 12;done
    python -u code/native_joint.py "$root/seconds" 8 >seconds/logs/native.log 2>&1;;
 *) exit 2;;
esac
