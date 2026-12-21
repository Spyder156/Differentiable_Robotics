#!/usr/bin/env bash
# Four closed-loop evaluations in parallel (one simulator each): ours, fixed-25 same decoder, fixed-10 same decoder, open-loop slot fixed-10.
set -uo pipefail
cd /workspace/sim; mkdir -p /workspace/aktok/sim_eval
N=${N_INIT:-10}; S=${SUITES:-spatial,object,goal}
launch() { (setsid nohup env RUN=$1 SUITES=$S N_INIT=$N PORT=$2 OUT_TAG=$1 python3 sim_eval.py > /workspace/aktok/sim_eval/$1.log 2>&1 < /dev/null &); }
launch tok6_dest_turns_p01 5611
launch tok6_dest_fixed25   5612
launch tok6_dest_fixed10   5613
launch tok6_slot_fixed10   5614
sleep 2; pgrep -af "sim_eval.py" | grep -v pgrep | wc -l
