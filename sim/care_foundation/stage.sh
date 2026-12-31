#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
host=(bash sim/care_foundation/host.sh)
dest=/workspace/care_foundation
"${host[@]}" "mkdir -p $dest; if test -f $dest/calendar.py; then mv $dest/calendar.py $dest/calendar_legacy.txt; fi"
tar -cf - -C sim/care_foundation protocol.json run.sh rollout.py study.py ablation.py ablation_protocol.json confirmation.py confirmation.json stock_reference.py replay.py deadline.py clauses.py repair.py reference_protocol.json allocation.py allocation_protocol.json allocation_confirmation.py allocation_confirmation.json plan_calendar.py calendar_protocol.json noise.py noise_protocol.json -C ../fair_motion_teacher common.py observer.py -C ../matched_dual_pretrained flow.py -C .. sim_client.py sim_server.py -C "$base/fair_motion/teacher" turn.pt | "${host[@]}" "tar --no-same-owner -xf - -C $dest"
