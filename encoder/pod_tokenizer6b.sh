#!/usr/bin/env bash
# v6b: same joint training with a 3-move autoregressive rollout loss (errors compound through the policy's own history), cuts on the mixer's output vs fixed 10
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT; cd "$(dirname "$0")"
r() { echo "=== $1 ==="; shift; "$@"; }
r "roll turns_z p005" env CUTS=turns_z PROM=0.05 W=5 ROLL=3 RUN=tok8r_turnsz_p005 python tokenizer_train6.py
r "roll fixed 10"     env CUTS=fixed SEG_LEN=10 ROLL=3   RUN=tok8r_fixed10      python tokenizer_train6.py
echo "DONE chain v6b train"
cd /workspace/sim
L() { (setsid nohup env RUN=$1 SUITES=spatial,object,goal N_INIT=10 PORT=$2 OUT_TAG=$3 STALL=0 ARRIVE=0.25 MAX_CHUNK=60 MIN_CHUNK=3 REFINE=0 TIME_FACTOR=$4 python3 sim_eval.py > /workspace/aktok/sim_eval/$3.log 2>&1 < /dev/null &); }
L tok8r_turnsz_p005 5811 v6r_turnsz_p005 1.3; L tok8r_fixed10 5812 v6r_fixed10 0
echo "v6b evals launched"
