#!/usr/bin/env bash
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
echo "=== refine+len turns ==="; STAGE=2 BASE=tok6_dest_turns_p01 POLICY=refine LEN=1 DECODER=dest CUTS=turns_dino PROM=0.1 W=5 RUN=tok6_dest_turns_p01_refine_len python tokenizer_train5.py
echo "DONE chain len"
