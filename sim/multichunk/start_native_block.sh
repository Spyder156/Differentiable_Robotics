#!/usr/bin/env bash
set -euo pipefail
block="${1:?device block}"
cd /workspace/aktok/multichunk
mkdir -p "native/worker_$block"
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash code/run_reference.sh
python -u code/rollout.py --manifest protocol/hardware_sentinel.jsonl --kind anchor --model hardware_anchor \
    --weights /workspace/aktok/tokenizer5/tok7_lang_fixed10/model.pt --seed 11 --schedule fixed10 \
    --parallel 2 --port 17227 --frame-stride 8
python -u evaluation_code/deadline.py run --block "$block" --parallel 4 --port 17200
