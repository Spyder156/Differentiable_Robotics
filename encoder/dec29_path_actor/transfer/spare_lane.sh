#!/bin/bash
set -euo pipefail
P=/workspace/aktok/dec29_path_actor;R=$P/transfer
cd "$R"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$P/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export HF_HOME=/workspace/aktok/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
# Timed resource check with four active singleton clients used 4.02 CPU cores of 5.1 and 65% GPU.
flock -n logs/worker4.mutex python -u code/native.py 4 >logs/native4.log 2>&1
while ! test -s native.complete; do
  if test "$(find receipts -name '*.json' | wc -l)" -eq 2352 && test "$(find test -name '*.npz' | wc -l)" -eq 2352; then
    date -u '+%FT%TZ' >native.finalizing
    mv native.finalizing native.complete
    break
  fi
  sleep 15
done
