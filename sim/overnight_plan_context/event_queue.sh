#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/joint/plan_context
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until [[ $(find "$root/native" -type f -path '*_learned/*.npz' | wc -l) -eq 1200 ]];do sleep 30;done
/home/raghav/miniconda3/bin/python sim/overnight_plan_context/event_anticipation.py "$root" score

