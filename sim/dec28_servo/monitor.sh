#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$r/logs"
while ! { test -s "$r/penalty/logs/shard_0.complete" && test -s "$r/penalty/logs/shard_1.complete"; };do
  python "$r/code/report.py" "$r" --partial >> "$r/logs/report.log" 2>&1
  sleep 120
done
python "$r/code/report.py" "$r" >> "$r/logs/report.log" 2>&1
python "$r/code/figure.py" "$r" >> "$r/logs/report.log" 2>&1
date -u > "$r/primary.complete"
while ! { test -s "$r/adaptive/logs/shard_0.complete" && test -s "$r/adaptive/logs/shard_1.complete"; };do
  python "$r/code/adaptive_report.py" "$r/adaptive" --partial >> "$r/logs/report.log" 2>&1
  sleep 150
done
python "$r/code/adaptive_report.py" "$r/adaptive" >> "$r/logs/report.log" 2>&1
date -u > "$r/scored.complete"
