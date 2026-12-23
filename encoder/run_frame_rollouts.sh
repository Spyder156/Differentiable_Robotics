#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p online
/workspace/sim/venv/bin/python code/frame_task_map.py tasks.json
for seed in 11 22 33; do
    for method in raw_frame smooth_frame inertia_frame direction_frame inertia_fixed inertia_credit inertia_detach; do
        while ! test -f "models/${method}_${seed}.json"; do sleep 10; done
        python -u code/frame_eval.py --weights "models/${method}_${seed}.pt" --out "online/${method}_${seed}.json" --task-map tasks.json
    done
done
