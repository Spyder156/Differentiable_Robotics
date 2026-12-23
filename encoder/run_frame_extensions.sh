#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim" HF_HOME=/workspace/aktok/hf
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p online
if test "$1" = timing; then
    python -u code/frame_timing.py --out models
    for seed in 11 22 33; do
        for arm in shuffle midpoint forced_shuffle; do
            method=inertia_credit; extra=()
            case "$arm" in
                shuffle) method=inertia_shuffle ;;
                midpoint) extra=(--force midpoint) ;;
                forced_shuffle) extra=(--force shuffle) ;;
            esac
            python -u code/frame_eval.py --weights "models/${method}_${seed}.pt" --out "online/inertia_${arm}_${seed}.json" --task-map tasks.json --port 6430 "${extra[@]}"
        done
    done
else
    for seed in 11 22 33; do
        for src in raw inertia; do
            for arm in adapted continued; do
                name="${src}_${arm}_${seed}"
                while ! test -f "models/$name.json"; do sleep 10; done
                python -u code/frame_eval.py --weights "models/$name.pt" --out "online/$name.json" --task-map tasks.json --port 6450
            done
        done
    done
fi
