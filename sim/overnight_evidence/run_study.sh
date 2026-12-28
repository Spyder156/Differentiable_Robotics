#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
exec 9>study.supervisor.lock
flock -n 9 || { echo "Study supervisor already active";exit 1; }
export ACQUISITION_ROOT=$PWD MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p logs
for asset in protocol.json manifest.jsonl tangent_protocol.json recovery/protocol.json tracking/protocol.json; do test -s "$asset"; done
wait_marker(){ until [[ -e "$1" ]];do sleep 12;done; }
run(){ local log=$1;shift;"$@" >"logs/$log" 2>&1 & pids+=($!); }
pids=()
run collect.log bash code/launch_native.sh
run loss_labels.log python -u code/losslabels.py
run features.log bash -c 'until [[ -f dino.ready && -f dino.libs ]];do sleep 8;done;python -u code/features.py'
source_fits(){ wait_marker features.complete;python -u code/train.py --phase 0;python -u code/train.py --phase 1;touch heads.complete; }
eval_fits(){ wait_marker features.complete;python -u code/evaluate.py --watch; }
inventory(){ wait_marker data.complete;python -u code/inventory.py; }
recover_gate(){ wait_marker models/prefix_vision_s33.json;wait_marker recovery/prefix_test.complete;python -u code/recovery_reader.py;wait_marker recovery/branches_cal.complete;python -u code/recovery_lock.py;python -u code/live_reader.py; }
extras(){ wait_marker heads.complete;python -u code/binding.py;python -u code/precision_revision.py;wait_marker physics_inventory.json;python -u code/visible.py;wait_marker turns_orthogonal.complete;python -u code/tangent_summary.py;wait_marker scores.complete;python -u code/stratified.py;python -u code/excursions.py; }
run train.log source_fits
run eval.log eval_fits
run inventory.log inventory
run decision_lock.log recover_gate
run other_analyses.log extras
for script in launch_recovery final_audits tracking_queue launch_turns launch_turn_null orthogonal_turns uniform_turns sensory_queue atlas_queue gentle_source gentle_queue finish;do
  run "$script.log" bash "code/$script.sh"
done
for pid in "${pids[@]}";do wait "$pid";done
