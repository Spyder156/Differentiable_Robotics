#!/usr/bin/env bash
set -euo pipefail
out=/media/raghav/HardDrive1/ActionTokenisation/dec29_joint_deployment
code=$(cd "$(dirname "$0")" && pwd)
py=/home/raghav/miniconda3/bin/python
while [[ ! -s "$out/native.complete" || ! -s "$out/native_lock.json" ]]; do sleep 20; done
until [[ $(ls "$out"/records/*.npz | wc -l) -eq 576 ]]; do sleep 10; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" "$code/summarize.py" "$out"
"$py" "$code/reader.py" "$out"
"$py" "$code/verify_reader.py" "$out"
mkdir -p "$out/source"
cp "$code"/*.py "$code"/*.html "$code"/*.sh "$out/source/"
