#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/recovery_integration/mechanism
mkdir -p "$root/results" "$root/logs"
while true; do
    bash sim/recovery_integration_mechanism/remote.sh pull results/ "$root/results/" || { sleep 3; continue; }
    if bash sim/recovery_integration_mechanism/remote.sh exec 'test -e /workspace/mechanism/finished'; then
        bash sim/recovery_integration_mechanism/remote.sh pull results/ "$root/results/"
        bash sim/recovery_integration_mechanism/remote.sh pull logs/ "$root/logs/"
        exit 0
    fi
    sleep 30
done
