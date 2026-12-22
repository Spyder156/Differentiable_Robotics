#!/usr/bin/env bash
# language-aware, finer motions (prominence 0.03) + termination variants of the 0.05 model
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
cd /workspace/sim
L() { (setsid nohup env RUN=$1 SUITES=spatial,object,goal N_INIT=10 PORT=$2 OUT_TAG=$3 STALL=0 ARRIVE=$4 MAX_CHUNK=60 MIN_CHUNK=3 REFINE=0 TIME_FACTOR=$5 python3 sim_eval.py > /workspace/aktok/sim_eval/$3.log 2>&1 < /dev/null &); }
L tok7_lang_turns_p005 5681 lang_turns_p005_tf10 0.25 1.0
L tok7_lang_turns_p005 5682 lang_turns_p005_arr035 0.35 1.3
cd /workspace/encoder
echo "=== lang turns p003 ==="; USE_LANG=1 TASK_EMB=0 DECODER=dest CUTS=turns_dino PROM=0.03 W=5 LEN=1 RUN=tok7_lang_turns_p003 python tokenizer_train5.py
cd /workspace/sim; L tok7_lang_turns_p003 5683 lang_turns_p003 0.25 1.3
echo "DONE chain fine2"
