#!/usr/bin/env bash
set -euo pipefail
host=(bash probe/attention_motor_host.sh)
until "${host[@]}" 'test -f /workspace/attention_motor/data.ready';do sleep 3;done
tar -C probe -cf - attention_motor.py attention_motor_fit.py attention_motor_protocol.json | "${host[@]}" 'tar --no-same-owner -xf - -C /workspace/attention_motor'
"${host[@]}" 'cd /workspace/attention_motor; nohup env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u attention_motor_fit.py > fit.log 2>&1 </dev/null &'
