#!/usr/bin/env bash
# Joint policy+decoder fine-tuning (FT2) for every matched run and seed, starting from the saved stage-1 models.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
for S in 0 1 2; do
  [ "$S" = 0 ] || r "ft2 s$S turns p01" env SEED=$S CUTS=turns_dino PROM=0.1 W=5 FT2=1 STAGE=2 BASE=tok5_turns_p01_s$S RUN=tok5_turns_p01_s${S}_ft2 python tokenizer_train4.py
  [ "$S" = 0 ] || r "ft2 s$S fixed 25"  env SEED=$S CUTS=fixed SEG_LEN=25 FT2=1 STAGE=2 BASE=tok5_fixed25_s$S RUN=tok5_fixed25_s${S}_ft2 python tokenizer_train4.py
  r "ft2 s$S turns p015" env SEED=$S CUTS=turns_dino PROM=0.15 W=5 FT2=1 STAGE=2 BASE=tok5_turns_p015_s$S RUN=tok5_turns_p015_s${S}_ft2 python tokenizer_train4.py
  r "ft2 s$S fixed 37"   env SEED=$S CUTS=fixed SEG_LEN=37 FT2=1 STAGE=2 BASE=tok5_fixed37_s$S RUN=tok5_fixed37_s${S}_ft2 python tokenizer_train4.py
done
r "ft2 s0 fixed 10" env SEED=0 CUTS=fixed SEG_LEN=10 FT2=1 STAGE=2 BASE=tok5_fixed10_s0 RUN=tok5_fixed10_s0_ft2 python tokenizer_train4.py
echo "DONE chain ft2"
