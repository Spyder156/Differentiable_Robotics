#!/bin/bash
set -euo pipefail
P=/workspace/aktok/dec29_path_actor
R=$P/transfer
cd "$R"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$P/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export HF_HOME=/workspace/aktok/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
until test -s regimes/half/fit.complete && test -f /workspace/dec28/sim_ready && test -f /workspace/dec28/vision_ready; do sleep 6; done
# Independent clients retain singleton vision and never split an instruction/initialization block.
for lane in 0 1 2 3; do
  nohup flock -n "logs/worker$lane.mutex" python -u code/native.py "$lane" >"logs/native$lane.log" 2>&1 </dev/null &
done
wait
count=$(find receipts -name '*.json' | wc -l)
if test "$count" -ne 2352; then echo "Incomplete verified scene receipts: $count/2352"; exit 1; fi
date -u '+%FT%TZ' > native.complete
