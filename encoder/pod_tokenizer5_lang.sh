#!/usr/bin/env bash
# language-aware mixing, no task-id crutch: ours (turns 0.05 + length head), fixed 10, fixed 25. Then closed-loop evals.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
python text_embed.py
r() { echo "=== $1 ==="; shift; "$@"; }
r "lang turns p005" env USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=turns_dino PROM=0.05 W=5 LEN=1 RUN=tok7_lang_turns_p005 python tokenizer_train5.py
r "lang fixed 10"   env USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=fixed SEG_LEN=10 RUN=tok7_lang_fixed10 python tokenizer_train5.py
r "lang fixed 25"   env USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=fixed SEG_LEN=25 RUN=tok7_lang_fixed25 python tokenizer_train5.py
echo "DONE chain lang"
cd /workspace/sim
L() { (setsid nohup env RUN=$1 SUITES=spatial,object,goal N_INIT=10 PORT=$2 OUT_TAG=$3 STALL=0 ARRIVE=0.25 MAX_CHUNK=60 MIN_CHUNK=3 REFINE=0 TIME_FACTOR=$4 python3 sim_eval.py > /workspace/aktok/sim_eval/$3.log 2>&1 < /dev/null &); }
L tok7_lang_turns_p005 5671 lang_turns_p005 1.3; L tok7_lang_fixed10 5672 lang_fixed10 0; L tok7_lang_fixed25 5673 lang_fixed25 0
echo "lang evals launched"
