#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while ! { test -s "$r/scored.complete" && test -s "$r/supervised_pose/logs/shard_0.complete" && test -s "$r/supervised_pose/logs/shard_1.complete"; };do sleep 45;done
python "$r/code/pose_report.py" "$r/supervised_pose"
python "$r/code/scene_audit.py" "$r"
python "$r/code/trajectory_audit.py" "$r"
python "$r/code/report.py" "$r"
python "$r/code/finish.py" "$r"
