#!/usr/bin/env bash
set -euo pipefail
host=(bash sim/care_motor/host.sh)
h=/media/raghav/HardDrive1/ActionTokenisation/fair_motion/pi_mini
"${host[@]}" 'mkdir -p /workspace/fair_openpi /workspace/care_motor/parents'
tar -cf - -C sim/fair_openpi mini.py train.py bank.py deploy.py measured_feedback.py | "${host[@]}" 'tar --no-same-owner -xf - -C /workspace/fair_openpi'
for seed in 11 22 33; do
  tar -cf - -C "$h/runs" "stock_$seed/step38400.msgpack" "stock_$seed/step38400.json" | "${host[@]}" 'tar --no-same-owner -xf - -C /workspace/care_motor/parents'
done
"${host[@]}" 'touch /workspace/care_motor/parents.ready'
