#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
out=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_recovery
py=/home/raghav/miniconda3/bin/python
while [[ ! -s "$out/results.json" || ! -s "$out/witness/new_task_g00_r3.npz" ]]; do
    for unit in dec29-path-native dec29-path-camera dec29-path-decide dec29-path-witness; do
        if systemctl --user is-failed --quiet "$unit"; then echo "$unit requires attention" >&2;exit 1;fi
    done
    sleep 15
done
OPENBLAS_NUM_THREADS=1 "$py" "$code/publish.py" "$out"
OPENBLAS_NUM_THREADS=1 "$py" "$code/verify.py" "$out"
mkdir -p "$out/source"
cp "$code"/*.py "$code"/*.sh "$code/viewer.html" "$out/source/"

