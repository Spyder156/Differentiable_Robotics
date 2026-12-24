#!/usr/bin/env bash
set -euo pipefail
cd /workspace/aktok/grasp_branch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while true; do
    rewards=$(find stopping/train_rewards -name 'f*.json' | wc -l)
    features=$(find stopping/features -name 'f*.npz' | wc -l)
    if (( rewards == 240 && features == 960 )); then break; fi
    sleep 10
done
python -u code/stopping.py stopping timing
python -u code/stopping_analysis.py stopping timing
