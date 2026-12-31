#!/usr/bin/env bash
set -euo pipefail
host=(bash probe/attention_motor_host.sh)
until "${host[@]}" 'mkdir -p /workspace/attention_motor/data';do sleep 3;done
tar -cf - -C /media/raghav/HardDrive1/ActionTokenisation/care_study/motor/foundation/calibration . | "${host[@]}" 'tar --no-same-owner -xf - -C /workspace/attention_motor/data && touch /workspace/attention_motor/data.ready'
