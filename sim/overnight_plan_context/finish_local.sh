#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/joint/plan_context
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [[ -s "$root/verified.json" && -s "$root/source/live_parity.json" ]];do sleep 30;done
until [[ $(find "$root/native" -name '*.npz' -type f | wc -l) -eq 4080 ]];do sleep 20;done
python_bin=/home/raghav/miniconda3/bin/python
"$python_bin" sim/overnight_plan_context/source_summary.py "$root"
"$python_bin" sim/overnight_plan_context/event_anticipation.py "$root" score
"$python_bin" sim/overnight_plan_context/turn_effect.py "$root"
"$python_bin" sim/overnight_plan_context/deliver.py "$root"

