#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity
base=/media/raghav/HardDrive1/ActionTokenisation
root=/workspace/continuity_medium
r=(bash artifacts/dec28/remote.sh clock)
python sim/continuity_ordinary/register.py "$base/continuity_medium"
tar -C "$base/continuity_medium" -cf - ordinary/protocol.json | "${r[@]}" "tar -C $root --no-same-owner -xf -"
"${r[@]}" "mkdir -p $root/ordinary/code"
tar -C sim/continuity_ordinary -cf - field.py report.py standalone.py launch.sh | "${r[@]}" "cd $root && tar -C ordinary/code --no-same-owner -xf - && cp ordinary/code/field.py ordinary/code/standalone.py . && cp ordinary/code/report.py ordinary_report.py"
"${r[@]}" "cd $root && if [[ ! -e ordinary/parallel.active ]];then (nohup bash ordinary/code/launch.sh >ordinary/launch.log 2>&1 </dev/null &);fi"
