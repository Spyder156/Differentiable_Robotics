#!/usr/bin/env bash
# closed-loop-ready stack: ours (dest + turn cuts), fixed chunks with the same decoder (25 and 10), and the open-loop chunk baseline (slot + fixed 10)
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
r "dest turns p01" env DECODER=dest CUTS=turns_dino PROM=0.1 W=5 RUN=tok6_dest_turns_p01 python tokenizer_train5.py
r "dest fixed 25"  env DECODER=dest CUTS=fixed SEG_LEN=25     RUN=tok6_dest_fixed25    python tokenizer_train5.py
r "slot fixed 10"  env DECODER=slot CUTS=fixed SEG_LEN=10     RUN=tok6_slot_fixed10    python tokenizer_train5.py
r "dest fixed 10"  env DECODER=dest CUTS=fixed SEG_LEN=10     RUN=tok6_dest_fixed10    python tokenizer_train5.py
echo "DONE chain v5"
