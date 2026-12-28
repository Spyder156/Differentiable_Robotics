#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
until [[ -f sim.ready && -f libs.ready ]];do sleep 5;done
sim=/workspace/sim/venv/bin/python
"$sim" -u code/collect.py --pilot --shard 0 --shards 4 >logs/pilot.log 2>&1
if ! grep -q COMPLETE logs/pilot.log;then exit 1;fi
workers=6
pids=()
for ((s=0;s<workers;s++)); do
 (for try in 1 2 3;do "$sim" -u code/collect.py --shard "$s" --shards "$workers" >>"logs/collect_$s.log" 2>&1 && exit 0; sleep 6;done;exit 1) &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
touch data.complete
