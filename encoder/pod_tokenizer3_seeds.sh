#!/usr/bin/env bash
# Seeds 1 and 2 for the key matched-count comparisons (seed 0 already ran): turns prom 0.15 vs fixed 37, turns prom 0.1 vs fixed 25.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
for S in 1 2; do
  echo "=== seed $S turns p015 ==="; SEED=$S CUTS=turns_dino PROM=0.15 W=5 RUN=tok4_turns_dino_p015_s$S python tokenizer_train3.py
  echo "=== seed $S fixed 37 ==="; SEED=$S CUTS=fixed SEG_LEN=37 RUN=tok4_fixed_len37_s$S python tokenizer_train3.py
  echo "=== seed $S turns p01 ==="; SEED=$S CUTS=turns_dino PROM=0.1 W=5 RUN=tok4_turns_dino_s$S python tokenizer_train3.py
  echo "=== seed $S fixed 25 ==="; SEED=$S CUTS=fixed SEG_LEN=25 RUN=tok4_fixed_len25_s$S python tokenizer_train3.py
done
echo "DONE seeds"
