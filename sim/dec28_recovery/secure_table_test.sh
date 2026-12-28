#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RECOVERY_TRACK_MEMORY=1
/workspace/sim/venv/bin/python -u code/stable_prep.py .
sha256sum code/stable_world.py code/stable_observed.py code/destination.py relative.npz adapted_locator.pt fresh_plates/destination/{reference_pose.npy,reference_v2.npz,states/base_states.npy} >fresh_plates/lock.txt
pids=()
for label in affected_replay fresh_plates;do
  if test "$label" = affected_replay;then groups=7;else groups=0,1,2,3,4,5,6,7;fi
  for j in 0 1 2 3;do /workspace/sim/venv/bin/python -u code/stable_observed.py "$label" "$j" "$groups" >"logs/${label}_$j.log" 2>&1 </dev/null & pids+=($!);done
done
fail=0;for p in "${pids[@]}";do wait "$p" || fail=1;done
test "$fail" -eq 0
python code/destination_report.py fresh_plates
python code/stable_result.py .
date -u >visual_goal_replication.complete
