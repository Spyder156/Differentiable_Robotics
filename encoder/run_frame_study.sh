#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim"
export HF_HOME=/workspace/aktok/hf OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for seed in 11 22 33; do
    for source in raw smooth inertia direction; do
        python -u code/frame_policy.py --source "$source" --seeds "$seed" --out models
    done
    python -u code/frame_policy.py --source inertia --out models --modes fixed credit detach --seeds "$seed"
done
