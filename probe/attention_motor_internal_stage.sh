#!/usr/bin/env bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
r="$H/attention_motor/internal"; mkdir -p "$r"
python3 probe/attention_motor_internal_stage.py "$H/attention_motor" > "$r/roster.json"
cp probe/attention_motor_internal_protocol.json "$r/protocol.json"
bash probe/attention_motor_host.sh 'mkdir -p /workspace/attention_internal/parents'
tar -cf - -C "$r" roster.json protocol.json -C "$PWD/probe" attention_motor_internal_stage.py -C "$PWD/sim/fair_motion_flow" acquire.py -C "$PWD/sim/fair_openpi" mini.py bank.py train.py deploy.py -C "$H/fair_motion/pi_mini" normalization.json | bash probe/attention_motor_host.sh 'tar -C /workspace/attention_internal --no-same-owner -xf -'
bash probe/attention_motor_host.sh 'cd /workspace/attention_internal; nohup /opt/aktok_openpi_recovery/venv/bin/python -u attention_motor_internal_stage.py > acquire.log 2>&1 </dev/null &'
for seed in 11 22 33; do
    tar -C "$H/fair_motion/pi_mini/runs" -cf - "stock_$seed/step38400.msgpack" "stock_$seed/step38400.json" | bash probe/attention_motor_host.sh 'tar -C /workspace/attention_internal/parents --no-same-owner -xf -'
done
bash probe/attention_motor_host.sh 'touch /workspace/attention_internal/parents.ready'
