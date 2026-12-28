#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
until [[ -f data.complete ]];do sleep 15;done
sim=/workspace/sim/venv/bin/python
batch(){
  local stage=$1 split=$2 n=$3
  local pids=()
  for ((s=0;s<n;s++));do
    (for retry in 1 2 3;do "$sim" -u code/recovery_native.py --stage "$stage" --split "$split" --shard "$s" --shards "$n" >> "logs/recovery_${stage}_${split}_${s}.log" 2>&1 && exit 0; sleep 5;done;exit 1)&
    pids+=($!)
  done
  for pid in "${pids[@]}";do wait "$pid";done
  touch "recovery/${stage}_${split}.complete"
}
batch prefix cal 6
batch prefix test 6
batch branches cal 6
until [[ -s recovery/decision_lock.json ]];do sleep 10;done
batch branches test 6
until [[ -f recovery/live_ready ]];do sleep 10;done
batch live test 4
