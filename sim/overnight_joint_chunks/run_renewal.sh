#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_joint
export PYTHONPATH="$root/code:$root/actor:$root/inputs" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$root/inputs/sim_server.py"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
cd "$root"
case "${1:?stage}" in
 train)
    until [[ -s fit.complete ]];do sleep 12;done
    python -u code/train_renewal.py train "$root" >logs/renewal_train.log 2>&1;;
 native)
    until [[ -s native.complete && -s renewal_models/fixed_11.json ]];do sleep 12;done
    python -u code/native_renewal.py "$root" 8 >logs/renewal_native.log 2>&1;;
 *) exit 2;;
esac
