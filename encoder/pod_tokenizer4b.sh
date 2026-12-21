#!/usr/bin/env bash
# v4 chain (faster stage-2 eval). Seed-0 block first, then decoder fine-tuning (FT2) and destination-noise variants on the
# matched pairs, then seeds 1,2. Runs tok5_turns_p01_s0 and tok5_fixed25_s0 already exist from the first chain.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
r "s0 turns p015"  env SEED=0 CUTS=turns_dino PROM=0.15 W=5 RUN=tok5_turns_p015_s0 python tokenizer_train4.py
r "s0 fixed 37"    env SEED=0 CUTS=fixed SEG_LEN=37     RUN=tok5_fixed37_s0    python tokenizer_train4.py
r "s0 fixed 10"    env SEED=0 CUTS=fixed SEG_LEN=10     RUN=tok5_fixed10_s0    python tokenizer_train4.py
r "FT2 turns p01"  env SEED=0 CUTS=turns_dino PROM=0.1  W=5 FT2=1 STAGE=2 BASE=tok5_turns_p01_s0 RUN=tok5_turns_p01_s0_ft2 python tokenizer_train4.py
r "FT2 fixed 25"   env SEED=0 CUTS=fixed SEG_LEN=25     FT2=1 STAGE=2 BASE=tok5_fixed25_s0 RUN=tok5_fixed25_s0_ft2    python tokenizer_train4.py
r "noise turns p01" env SEED=0 CUTS=turns_dino PROM=0.1 W=5 DEST_NOISE=0.2 RUN=tok5_turns_p01_s0_dn02 python tokenizer_train4.py
r "noise fixed 25"  env SEED=0 CUTS=fixed SEG_LEN=25    DEST_NOISE=0.2 RUN=tok5_fixed25_s0_dn02    python tokenizer_train4.py
for S in 1 2; do
  r "s$S turns p01"  env SEED=$S CUTS=turns_dino PROM=0.1  W=5 RUN=tok5_turns_p01_s$S  python tokenizer_train4.py
  r "s$S fixed 25"   env SEED=$S CUTS=fixed SEG_LEN=25     RUN=tok5_fixed25_s$S    python tokenizer_train4.py
  r "s$S turns p015" env SEED=$S CUTS=turns_dino PROM=0.15 W=5 RUN=tok5_turns_p015_s$S python tokenizer_train4.py
  r "s$S fixed 37"   env SEED=$S CUTS=fixed SEG_LEN=37     RUN=tok5_fixed37_s$S    python tokenizer_train4.py
done
echo "DONE chain v4b"
