#!/usr/bin/env bash
# penalty sweep for learned chunks, shorter runs (held-out error was best early), then fixed chunks matched to each count
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT STEPS=1500 EVAL_EVERY=250
cd "$(dirname "$0")"
for RHO in 0.3 0.1 0.03 0.01; do
  MODE=learned RHO=$RHO RUN=tok_learned_rho$RHO python tokenizer_train.py
  L=$(python -c "import json; r=json.load(open('$ROOT/tokenizer/tok_learned_rho$RHO/log.json'))[-1]; print(max(2, int(round(r['seg_len_median']))))")
  echo "rho $RHO -> median segment length $L"
  MODE=fixed SEG_LEN=$L RUN=tok_fixed_len$L python tokenizer_train.py
done
echo "DONE sweep"
