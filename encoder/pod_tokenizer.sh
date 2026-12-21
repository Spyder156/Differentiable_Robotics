#!/usr/bin/env bash
# learned chunks first, then fixed chunks matched to the learned median length, fixed 10, and gripper cuts.
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
MODE=learned RHO=${RHO:-1.0} RUN=tok_learned_rho${RHO:-1.0} python tokenizer_train.py
L=$(python -c "import json; r=json.load(open('$ROOT/tokenizer/tok_learned_rho${RHO:-1.0}/log.json'))[-1]; print(max(2, int(round(r['seg_len_median']))))")
echo "learned median segment length: $L"
MODE=fixed SEG_LEN=$L RUN=tok_fixed_matched python tokenizer_train.py
MODE=fixed SEG_LEN=10 RUN=tok_fixed10 python tokenizer_train.py
MODE=gripper RUN=tok_gripper python tokenizer_train.py
echo "DONE all tokenizer runs"
