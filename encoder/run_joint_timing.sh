#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 11 22 33; do
    for arm in fixed credit detach; do
        name="inertia_${arm}"
        if ! test -f "models/${name}_adapted_${seed}.json"; then
            python -u code/frame_adapt.py --weights "models/${name}_${seed}.pt" --out models
        fi
    done
done
for seed in 11 22 33; do
    for arm in fixed credit detach; do
        name="inertia_${arm}_adapted_${seed}"
        python -u code/frame_eval.py --weights "models/$name.pt" --out "online/$name.json" --task-map tasks.json --port 6470
    done
done
