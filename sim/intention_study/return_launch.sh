#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/intention_study
r=/workspace/intention_study
host=(bash sim/intention_study/host.sh)
"${host[@]}" "mkdir -p $r/{code,return,logs}"
tar -C sim/intention_study -cf - return_{protocol,policy,demo,native,update,train}.py | "${host[@]}" "tar --no-same-owner -C $r/code -xf -"
tar -C "$base/return" -cf - protocol.json | "${host[@]}" "tar --no-same-owner -C $r/return -xf -"
"${host[@]}" "cd $r; (nohup flock -n return/train.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$r/code /opt/intention-actor/bin/python -u code/return_train.py >logs/return-train.log 2>&1 </dev/null &)"
