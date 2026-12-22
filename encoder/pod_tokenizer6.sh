#!/usr/bin/env bash
# v6 joint training: chunking chosen by the end loss (cuts on the mixer's own output) vs fixed chunks under identical joint training; then closed-loop evals
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
r "turns_z p005" env CUTS=turns_z PROM=0.05 W=5 RUN=tok8_turnsz_p005 python tokenizer_train6.py
r "fixed 10"     env CUTS=fixed SEG_LEN=10   RUN=tok8_fixed10      python tokenizer_train6.py
r "turns_z p010" env CUTS=turns_z PROM=0.10 W=5 RUN=tok8_turnsz_p010 python tokenizer_train6.py
r "fixed 25"     env CUTS=fixed SEG_LEN=25   RUN=tok8_fixed25      python tokenizer_train6.py
echo "DONE chain v6 train"
cd /workspace/sim
L() { (setsid nohup env RUN=$1 SUITES=spatial,object,goal N_INIT=10 PORT=$2 OUT_TAG=$3 STALL=0 ARRIVE=0.25 MAX_CHUNK=60 MIN_CHUNK=3 REFINE=0 TIME_FACTOR=$4 python3 sim_eval.py > /workspace/aktok/sim_eval/$3.log 2>&1 < /dev/null &); }
L tok8_turnsz_p005 5801 v6_turnsz_p005 1.3; L tok8_fixed10 5802 v6_fixed10 0; L tok8_turnsz_p010 5803 v6_turnsz_p010 1.3; L tok8_fixed25 5804 v6_fixed25 0
echo "v6 evals launched"
