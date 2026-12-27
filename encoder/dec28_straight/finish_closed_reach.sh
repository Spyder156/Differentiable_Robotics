#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/dec28_straight
out="$root/closed_reach"
code=$(cd "$(dirname "$0")" && pwd)
py=/home/raghav/miniconda3/bin/python
while [[ ! -s "$out/results.json" ]]; do
    if systemctl --user is-failed --quiet dec28-closed-reach.service; then
        echo "Native collection needs attention" >&2
        exit 1
    fi
    sleep 30
done
if [[ ! -s "$out/geometry/features.json" ]]; then
    OPENBLAS_NUM_THREADS=1 "$py" "$code/closed_reach_geometry.py" capture "$out"
fi
OPENBLAS_NUM_THREADS=1 "$py" "$code/closed_reach_geometry.py" analyze "$out"
OPENBLAS_NUM_THREADS=1 "$py" "$code/closed_reach_viewer.py" "$root"
OPENBLAS_NUM_THREADS=1 "$py" "$code/verify_closed_reach.py" "$out"
mkdir -p "$out/source"
for file in closed_reach{,_protocol,_report,_viewer,_parity,_geometry,_identical_views}.py closed_reach_viewer.html verify_closed_reach.py {run,finish}_closed_reach.sh offgrid_{jacobian,stream}.py counterfactual_capture.py; do
    cp "$code/$file" "$out/source/$file"
done

