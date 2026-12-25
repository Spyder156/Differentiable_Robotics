#!/usr/bin/env bash
set -eu
cd /workspace/aktok/multichunk
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u code/rollout.py --manifest protocol/reference.jsonl --kind anchor --model anchor_reference \
    --weights /workspace/aktok/tokenizer5/tok7_lang_fixed10/model.pt --seed 11 --schedule fixed10 \
    --parallel 3 --port 17227 --frame-stride 8
