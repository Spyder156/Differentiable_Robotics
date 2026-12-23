#!/usr/bin/env bash
set -eu
cd /workspace/aktok/frame_study_20261224
export HF_HOME=/workspace/aktok/hf RUN=tok7_lang_fixed10 SUITES=10 N_INIT=2 TASKS=0,2,4,6,8 PORT=6491
export OUT_TAG=frame_study_20261224_fixed10 LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim"
python -u /workspace/intent_probe/sim_eval.py
cp /workspace/aktok/sim_eval/"$OUT_TAG.json" reference_unseen.json
cp /workspace/aktok/sim_eval/intent_normal.json reference_familiar.json
