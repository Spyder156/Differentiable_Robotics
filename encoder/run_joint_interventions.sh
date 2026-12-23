#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u code/joint_intervention.py models
mkdir -p joint_interventions
for seed in 11 22 33; do
    for arm in midpoint shuffle; do
        python -u code/frame_eval.py --weights "models/inertia_credit_adapted_${seed}.pt" --out "joint_interventions/${arm}_${seed}.json" --task-map tasks.json --port 6530 --force "$arm"
    done
done
