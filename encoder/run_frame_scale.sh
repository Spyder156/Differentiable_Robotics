#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p scale/models scale/online
if test "$1" = train; then
    for src in inertia raw smooth; do
        python -u code/frame_policy.py --source "$src" --out scale/models --modes frame --ntrain 2000 --steps 4500
    done
else
    for seed in 11 22 33; do
        for src in inertia raw smooth; do
            name="${src}_frame_${seed}"
            while ! test -f "scale/models/$name.json"; do sleep 10; done
            python -u code/frame_eval.py --weights "scale/models/$name.pt" --out "scale/online/$name.json" --task-map tasks.json --port 6500
        done
    done
fi
