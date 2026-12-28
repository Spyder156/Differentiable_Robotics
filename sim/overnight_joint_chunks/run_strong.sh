#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_joint
export PYTHONPATH="$root/code:$root/actor:$root/inputs" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$root/inputs/sim_server.py"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
cd "$root"
case "${1:?stage}" in
 train)
    until [[ -s renewal_fit.complete && -s strong_source/bidi_11.json ]];do sleep 12;done
    python -u code/strong.py fit "$root" >logs/strong_train.log 2>&1;;
 native)
    until [[ -s renewal_native.complete && -s strong_models/stock_11.json ]];do sleep 12;done
    python -u code/native_renewal.py "$root" 8 strong >logs/strong_native.log 2>&1;;
 *) exit 2;;
esac
