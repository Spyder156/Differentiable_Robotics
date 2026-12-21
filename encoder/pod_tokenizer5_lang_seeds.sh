#!/usr/bin/env bash
# seeds 1,2 of the language-aware runs (no task-id crutch), then their closed-loop evaluations
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
for S in 1 2; do
  r "s$S lang turns p005" env SEED=$S USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=turns_dino PROM=0.05 W=5 LEN=1 RUN=tok7_lang_turns_p005_s$S python tokenizer_train5.py
  r "s$S lang fixed 10"   env SEED=$S USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=fixed SEG_LEN=10 RUN=tok7_lang_fixed10_s$S python tokenizer_train5.py
  r "s$S lang fixed 25"   env SEED=$S USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=fixed SEG_LEN=25 RUN=tok7_lang_fixed25_s$S python tokenizer_train5.py
done
echo "DONE chain lang seeds"
cd /workspace/sim
L() { (setsid nohup env RUN=$1 SUITES=spatial,object,goal N_INIT=10 PORT=$2 OUT_TAG=$3 STALL=0 ARRIVE=0.25 MAX_CHUNK=60 MIN_CHUNK=3 REFINE=0 TIME_FACTOR=$4 python3 sim_eval.py > /workspace/aktok/sim_eval/$3.log 2>&1 < /dev/null &); }
for S in 1 2; do L tok7_lang_turns_p005_s$S 56${S}1 lang_turns_p005_s$S 1.3; L tok7_lang_fixed10_s$S 56${S}2 lang_fixed10_s$S 0; L tok7_lang_fixed25_s$S 56${S}3 lang_fixed25_s$S 0; done
echo "lang seed evals launched"
