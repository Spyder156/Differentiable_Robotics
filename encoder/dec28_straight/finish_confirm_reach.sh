#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_straight
out="$r/confirm_reach"
code=$(cd "$(dirname "$0")" && pwd)
py=/home/raghav/miniconda3/bin/python
while [[ ! -s "$out/results.json" ]]; do
    if systemctl --user is-failed --quiet dec28-confirm-reach.service; then
        echo "Native confirmation needs attention" >&2; exit 1
    fi
    sleep 25
done
OPENBLAS_NUM_THREADS=1 "$py" "$code/confirm_reach_viewer.py" "$r"
OPENBLAS_NUM_THREADS=1 "$py" "$code/verify_confirm_reach.py" "$r"
mkdir -p "$out/source"
for file in confirm_reach_{native,protocol,report,viewer,bddl}.py confirm_reach_viewer.html verify_confirm_reach.py {run,finish}_confirm_reach.sh offgrid_stream.py closed_reach.py counterfactual_capture.py; do
    cp "$code/$file" "$out/source/$file"
done

