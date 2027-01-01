#!/usr/bin/env bash
set -euo pipefail
r=/workspace/intention_study
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
host=(bash sim/intention_study/host.sh)
"${host[@]}" "mkdir -p $r/{return_gate,logs,code}"
tar -C sim/intention_study -cf - return_gate_{policy,native,update,train}.py | "${host[@]}" "tar --no-same-owner -C $r/code -xf -"
tar -C "$h/return_gate" -cf - protocol.json | "${host[@]}" "tar --no-same-owner -C $r/return_gate -xf -"
"${host[@]}" "cd $r; (nohup flock -n return_gate/train.lock bash -c 'set -e; until test -s return/all_weights_lock.json;do sleep 8;done; exec flock return/train.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$r/code /opt/intention-actor/bin/python -u code/return_gate_train.py' >logs/return-gate.log 2>&1 </dev/null &)"
