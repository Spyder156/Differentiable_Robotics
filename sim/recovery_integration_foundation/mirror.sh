#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/recovery_integration/foundation
mkdir -p "$root/results"
while true; do
    bash sim/recovery_integration_mechanism/remote.sh pull foundation/results/ "$root/results/" || { sleep 4; continue; }
    if bash sim/recovery_integration_mechanism/remote.sh exec 'test -e /workspace/mechanism/foundation/finished'; then
        bash sim/recovery_integration_mechanism/remote.sh pull foundation/results/ "$root/results/"
        bash sim/recovery_integration_mechanism/remote.sh pull foundation/model.log "$root/model.log"
        bash sim/recovery_integration_mechanism/remote.sh pull foundation/rollouts.log "$root/rollouts.log"
        break
    fi
    sleep 30
done
