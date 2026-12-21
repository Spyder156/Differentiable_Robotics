#!/usr/bin/env bash
# After pod_tokenizer3.sh: rerun the next-move stage for the two runs whose stage 2 crashed (dtype bug), then prominence 0.15
# and its matched fixed baseline.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
while ! grep -q "DONE all tokenizer3 runs" $ROOT/tokenizer3.log; do sleep 60; done
echo "=== stage 2 only: turns_dino ==="; STAGE=2 CUTS=turns_dino PROM=0.1 W=5 RUN=tok4_turns_dino python tokenizer_train3.py
echo "=== stage 2 only: fixed 25 ==="; STAGE=2 CUTS=fixed SEG_LEN=25 RUN=tok4_fixed_len25 python tokenizer_train3.py
echo "=== turns_dino prom 0.15 ==="; CUTS=turns_dino PROM=0.15 W=5 RUN=tok4_turns_dino_p015 python tokenizer_train3.py
L=$(python -c "import json; print(max(2, int(round(json.load(open('$ROOT/tokenizer3/tok4_turns_dino_p015/log.json'))['len_median']))))")
echo "=== fixed matched L=$L ==="; CUTS=fixed SEG_LEN=$L RUN=tok4_fixed_len$L python tokenizer_train3.py
echo "=== viz + chunk on B ==="; RUN=tok4_turns_dino NDEMO=2 TASK=0 python tokenizer_viz3.py; RUN=tok4_fixed_len25 NDEMO=1 TASK=0 python tokenizer_viz3.py; RUN=tok4_turns_dino python chunk_on_B.py
echo "DONE tokenizer3b"
