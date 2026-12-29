#!/usr/bin/env bash
set -euo pipefail
root=/workspace/clock_transfer
base=/workspace/overnight_joint
export PYTHONPATH="$root/code:$base/actor:$base/inputs:$base/code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$base/inputs/sim_server.py"
cd "$root"
case "${1:?stage}" in
 fit) python -u code/transfer_fit.py "$root";;
 parity)
  python -u code/smoke_transfer.py "$root" && python -u code/source_replay.py "$root";;
 native)
  until [[ -s fit.complete && -s "$base/plan_context/native.complete.json" ]];do sleep 15;done
  python -u code/transfer_native.py "$root" && python -u code/transfer_score.py "$root";;
esac
