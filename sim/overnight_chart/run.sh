#!/usr/bin/env bash
set -euo pipefail
root=/workspace/camera_chart
export PYTHONPATH="$root/code:$root/motor:$root/actor_runtime:$root/inputs"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER="$root/inputs/sim_server.py"
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
cd "$root"
until [[ -f source.ready && -f packages.ready ]];do sleep 10;done
case "${1:?stage}" in
 representation)
  if [[ ! -s chart_fit.complete ]];then python -u code/train_chart.py "$root";fi
  python -u code/export.py "$root"
  date -u > export.complete;;
 fit)
  until [[ -s export.complete ]];do sleep 10;done
  for seed in 11 22 33;do for arm in bounded wide;do
   python -u -c 'from pathlib import Path;import sys;from train_motor import fit;fit(Path.cwd(),sys.argv[1],int(sys.argv[2]))' "$arm" "$seed"
  done;done
  date -u >fit.complete;;
 native)
  until [[ -s export.complete && -f simulator.ready && -s calibration.json ]];do sleep 10;done
  for seed in 11 22 33;do for arm in bounded wide;do
   until [[ -s "$arm/models/${arm}_${seed}.json" ]];do sleep 10;done
   if [[ ! -s "$arm/locks/${arm}_${seed}.complete" ]];then
    export INERTIA_V1C="$root/weights/$arm.pt"
    python -u -c 'from pathlib import Path;import sys;from deploy_motor import run;run(Path.cwd(),sys.argv[1],int(sys.argv[2]),8,22910)' "$arm" "$seed"
   fi
  done;done
  date -u >native.complete
  python -u code/chart_scores.py "$root";;
esac
