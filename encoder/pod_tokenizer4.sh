#!/usr/bin/env bash
# v4 destination decoder: turns 0.10 vs fixed 25, turns 0.15 vs fixed 37, fixed 10 reference; seeds 0,1,2.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
for S in 0 1 2; do
  echo "=== seed $S turns p01 ===";  SEED=$S CUTS=turns_dino PROM=0.1  W=5 RUN=tok5_turns_p01_s$S  python tokenizer_train4.py
  echo "=== seed $S fixed 25 ===";   SEED=$S CUTS=fixed SEG_LEN=25     RUN=tok5_fixed25_s$S    python tokenizer_train4.py
  echo "=== seed $S turns p015 ==="; SEED=$S CUTS=turns_dino PROM=0.15 W=5 RUN=tok5_turns_p015_s$S python tokenizer_train4.py
  echo "=== seed $S fixed 37 ===";   SEED=$S CUTS=fixed SEG_LEN=37     RUN=tok5_fixed37_s$S    python tokenizer_train4.py
  echo "=== seed $S fixed 10 ===";   SEED=$S CUTS=fixed SEG_LEN=10     RUN=tok5_fixed10_s$S    python tokenizer_train4.py
done
echo "DONE tokenizer4"
