#!/usr/bin/env bash
# finer motion chunks (prominence 0.05 and 0.07): shorter moves, more frequent re-prediction, still cut at turns. Full stack + length head.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
echo "=== turns p005 ==="; DECODER=dest CUTS=turns_dino PROM=0.05 W=5 LEN=1 RUN=tok6_dest_turns_p005_len python tokenizer_train5.py
echo "=== turns p007 ==="; DECODER=dest CUTS=turns_dino PROM=0.07 W=5 LEN=1 RUN=tok6_dest_turns_p007_len python tokenizer_train5.py
echo "DONE chain fine"
