#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
sha256sum -c destination/deployment.lock
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RECOVERY_TRACK_MEMORY=1
pids=()
for j in 0 1 2 3;do /workspace/sim/venv/bin/python -u code/destination_observed.py . "$j" >"logs/destination_observed$j.log" 2>&1 & pids+=($!);done
fail=0;for p in "${pids[@]}";do wait "$p" || fail=1;done
test "$fail" -eq 0
python code/destination_report.py .
date -u >destination/complete
