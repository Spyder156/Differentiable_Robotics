#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity
base=/media/raghav/HardDrive1/ActionTokenisation
out="$base/continuity_medium"
r=(bash artifacts/dec28/remote.sh clock)
d=/workspace/continuity_medium
"${r[@]}" "mkdir -p $d"
tar -C "$out" -cf - protocol.json natural_protocol.json oriented_protocol.json direction_protocol.json new_language.npz language_parity.json | "${r[@]}" "tar -C $d --no-same-owner -xf -"
tar -C sim/continuity_medium -cf - launch.sh study.py oriented.py natural_baselines.py direction_control.py | "${r[@]}" "tar -C $d --no-same-owner -xf -"
tar -C sim/dec29_path_clock -cf - path_model.py | "${r[@]}" "tar -C $d --no-same-owner -xf -"
"${r[@]}" "cd $d && nohup bash launch.sh >launch.log 2>&1 </dev/null &"
