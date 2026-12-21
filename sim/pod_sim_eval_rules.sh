#!/usr/bin/env bash
# switch-rule variants for the motion-token controller (the move ends on arrival or when progress stalls)
set -uo pipefail
cd /workspace/sim; N=${N_INIT:-10}; S=${SUITES:-spatial,object,goal}
launch() { (setsid nohup env RUN=tok6_dest_turns_p01 SUITES=$S N_INIT=$N PORT=$1 OUT_TAG=$2 STALL=$3 ARRIVE=$4 MAX_CHUNK=$5 MIN_CHUNK=5 python3 sim_eval.py > /workspace/aktok/sim_eval/$2.log 2>&1 < /dev/null &); }
launch 5621 turns_ruleA 6 0.25 50
launch 5622 turns_ruleB 4 0.35 40
launch 5623 turns_ruleC 10 0.15 60
sleep 2; pgrep -af "sim_eval.py" | grep -v pgrep | wc -l
