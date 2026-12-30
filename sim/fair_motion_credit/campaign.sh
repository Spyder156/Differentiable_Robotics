#!/usr/bin/env bash
set -euo pipefail
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
h=/media/raghav/HardDrive1/ActionTokenisation/fair_motion
r="$h/credit"
py=/home/raghav/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
wait_for() { while [[ ! -f "$1" ]]; do sleep 20; done; }
retry() { for try in 1 2 3; do if "$@"; then return 0; fi; sleep 10; done; return 1; }
wait_for "$r/source/release/verified.json"
if [[ ! -f "$r/models/weights_lock.json" ]]; then retry "$py" -u sim/fair_motion_credit/fit_dispatch.py; fi
# The supplementary fixed-magnitude fit uses the same private card briefly during the four-engine handoff.
wait_for "$h/curvature_credit/model_lock.json"
if [[ ! -f "$r/heldout/observed/verified.json" ]]; then
    retry "$py" -u sim/fair_motion_credit/dispatch.py --phase heldout --weights "$h/models/fixed_11_2400.pt"
    "$py" -u sim/fair_motion_credit/evidence.py --phase heldout --complete
fi
if [[ ! -f "$r/models/decision_lock.json" ]]; then retry "$py" -u sim/fair_motion_credit/blind.py; fi
# Multiple clocks, including an independent fixed mathematical cutter, are sealed before target scoring.
(
    wait_for "$h/curvature_credit/heldout/decision_lock.json"
    "$py" -u sim/fair_motion_credit/evidence.py --phase heldout --complete --release
    "$py" -u sim/fair_motion_credit/grade.py
) &
grading_pid=$!
retry "$py" -u sim/fair_motion_credit/whole_dispatch.py --stage seed11
"$py" -u sim/fair_motion_credit/whole_grade.py --progress
if [[ ! -f "$r/onpolicy/release/verified.json" ]]; then retry "$py" -u sim/fair_motion_credit/onpolicy_host.py; fi
(
    if [[ ! -f "$r/onpolicy/models/weights_lock.json" ]]; then retry "$py" -u sim/fair_motion_credit/onpolicy_fit.py; fi
) &
onpolicy_pid=$!
retry "$py" -u sim/fair_motion_credit/whole_dispatch.py --stage remaining
wait "$onpolicy_pid"
"$py" -u sim/fair_motion_credit/whole_grade.py
wait "$grading_pid"
"$py" -u sim/fair_motion_credit/support.py "$r/source/release"
"$py" -u sim/fair_motion_credit/support.py "$r/heldout/release"
"$py" -u sim/fair_motion_credit/reader.py
