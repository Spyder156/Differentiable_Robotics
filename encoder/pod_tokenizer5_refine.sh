#!/usr/bin/env bash
# stage 2 only, refine policy (predicts the end of the move in progress), from the saved stage-1 models
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
echo "=== refine turns ==="; STAGE=2 BASE=tok6_dest_turns_p01 POLICY=refine DECODER=dest CUTS=turns_dino PROM=0.1 W=5 RUN=tok6_dest_turns_p01_refine python tokenizer_train5.py
echo "=== refine fixed25 ==="; STAGE=2 BASE=tok6_dest_fixed25 POLICY=refine DECODER=dest CUTS=fixed SEG_LEN=25 RUN=tok6_dest_fixed25_refine python tokenizer_train5.py
echo "DONE chain refine"
