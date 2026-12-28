#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
sim=/workspace/sim/venv/bin/python
run(){ local stage=$1 n=$2;local -a pids=();for ((i=0;i<n;i++));do
 (for try in 1 2 3;do "$sim" -u code/tracking_native.py --stage "$stage" --shard "$i" --shards "$n" >>"logs/track_${stage}_$i.log" 2>&1 && exit 0;sleep 4;done;exit 1)&pids+=($!)
 done;for pid in "${pids[@]}";do wait "$pid";done;touch "tracking/$stage.complete"; }
until [[ -f recovery/branches_cal.complete ]];do sleep 10;done
run fit 3
python -u code/tracking_fit.py fit >logs/track_fit_head.log 2>&1
python -u code/tracking_scales.py >logs/tracking_scales.log 2>&1
run prefix 3
until [[ -f recovery/decision_lock.json ]];do sleep 10;done
python -u code/tracking_fit.py lock >logs/track_lock.log 2>&1
until [[ -f recovery/live_test.complete ]];do sleep 10;done
run paths 6
python -u code/tracking_live.py >logs/track_live_reader.log 2>&1 & livepid=$!
until [[ -f tracking/live.ready ]];do kill -0 "$livepid";sleep 3;done
run live 4
wait "$livepid"
python -u code/tracking_report.py >logs/track_report.log 2>&1
