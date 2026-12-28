#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
python code/register_gentle.py "$PWD"
if [[ ! -s gentle/observability_protocol.json ]]; then python code/gentle_visibility.py register; fi
until [[ -f tracking/live.complete ]];do sleep 8;done
if [[ ! -s gentle/observer_lock.json ]]; then python code/gentle_observe.py lock; fi
pids=()
for n in 0 1 2 3 4 5;do
  (for attempt in 1 2 3;do /workspace/sim/venv/bin/python -u code/gentle_native.py source "$n" 6 >>"logs/gentle_src_$n.log" 2>&1 && exit 0;sleep 5;done;exit 1)&pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
touch gentle/source.complete
