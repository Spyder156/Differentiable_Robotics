#!/bin/bash
set -euo pipefail
cd /workspace/aktok/dec28_policy
until [[ -e /workspace/dec28/staged && -x /workspace/sim/venv/bin/python ]]; do sleep 8; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
case "$1" in
  follower) until [[ -s followers/dino_11.json ]]; do sleep 10; done; exec python -u code/native_follower.py;;
  *) exec python -u code/dispatch.py --port "$1" --lane "$2";;
esac
