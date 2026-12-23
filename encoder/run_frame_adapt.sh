#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for seed in 11 22 33; do
    for src in raw inertia; do
        if ! test -f "models/${src}_adapted_${seed}.json"; then
            python -u code/frame_adapt.py --weights "models/${src}_frame_${seed}.pt" --out models
        fi
    done
done
