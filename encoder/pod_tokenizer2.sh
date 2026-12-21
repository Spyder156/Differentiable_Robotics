#!/usr/bin/env bash
# v2: smooth time embedding. learned chunks at four penalties, each with a fixed-chunk baseline matched in length; plus gripper and fixed-10.
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT STEPS=1500 EVAL_EVERY=250
cd "$(dirname "$0")"
for RHO in 1.0 0.3 0.1 0.03; do
  MODE=learned RHO=$RHO RUN=tok2_learned_rho$RHO python tokenizer_train2.py
  L=$(python -c "import json; r=json.load(open('$ROOT/tokenizer2/tok2_learned_rho$RHO/log.json'))[-1]; print(max(2, int(round(r['seg_len_median']))))")
  echo "rho $RHO -> median segment length $L"
  MODE=fixed SEG_LEN=$L RUN=tok2_fixed_len$L python tokenizer_train2.py
done
MODE=gripper RUN=tok2_gripper python tokenizer_train2.py
MODE=fixed SEG_LEN=10 RUN=tok2_fixed10 python tokenizer_train2.py
echo "DONE sweep2"
