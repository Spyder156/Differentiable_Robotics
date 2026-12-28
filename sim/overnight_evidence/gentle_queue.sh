#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
until [[ -f gentle/source.complete ]];do sleep 8;done
python -u code/gentle_physics.py source >logs/gentle_selection.log 2>&1
python -u code/gentle_observe.py >logs/gentle_stream_observers.log 2>&1 &
observer_pid=$!
pids=()
for n in 0 1 2 3 4 5;do
  (for tries in 1 2 3;do /workspace/sim/venv/bin/python -u code/gentle_native.py test "$n" 6 >>"logs/gentle_test_$n.log" 2>&1 && exit 0;sleep 3;done;exit 1)&pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
python -u code/gentle_physics.py test >logs/gentle_inventory.log 2>&1
python -u code/mosaic_export.py gentle >logs/gentle_export.log 2>&1 &
export_pid=$!
python -u code/gentle_retention_export.py >logs/gentle_retention_export.log 2>&1 &
ret_pid=$!
wait "$observer_pid"
wait "$export_pid" "$ret_pid"
python -u code/gentle_report.py >logs/gentle_report.log 2>&1
