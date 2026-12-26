#!/bin/bash
set -euo pipefail
root=/workspace/aktok/dec28_policy
cd "$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export PYTHONPATH="$root/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
if [[ "$1" == clocks ]]; then
 until [[ -s models/dino_33.json || -s models/dino_11.json ]]; do sleep 8; done
 while :; do
  done_models=0
  for s in 11 22 33; do for v in dino predictive straight; do
   if [[ -s routers/${v}_${s}_direct.json ]]; then done_models=$((done_models+1)); continue; fi
   if [[ -s models/${v}_${s}.json && -s models/${v}_${s}.pt ]]; then python -u code/train_clock.py "$v" "$s"; fi
  done; done
  if [[ "$done_models" == 9 ]]; then break; fi
  sleep 8
 done
else
 until [[ -s /workspace/dec28/staged && -s /workspace/dec28/python_ready ]]; do sleep 8; done
 python -u code/dispatch.py --port "$2" --lane "$3"
fi
