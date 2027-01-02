#!/usr/bin/env bash
set -euo pipefail
r=/workspace/full_pi_pilot
cd "$r"
export PYTHONPATH="$r/code/actor:$r/release/src:$r/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for chosen in stock turn;do
  bash code/job.sh fit flock -x activity/gpu.lock bash -c '
    set -eu
    mode=$1
    if [[ -s outputs/$mode/step000008/receipt.json && -s outputs/$mode/resume/ready.json ]];then exit 0;fi
    exec venv/bin/python -u code/actor/train.py --mode "$mode" --caps 8 --save-resume
  ' _ "$chosen" >"logs/actor/${chosen}_8_keyfix.log" 2>&1
done
