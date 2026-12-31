#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
root="${AKTOK_PROVISION_LOGS:-$base/fair_motion/reference}"
mkdir -p "$root"
host=(bash "${AKTOK_PROVISION_HOST:-sim/fair_motion_study/reference_host.sh}")
for attempt in {1..100}; do
    if "${host[@]}" 'mkdir -p /workspace/mechanism/pi_code /workspace/fair_reference'; then break; fi
    sleep 3
done
tar -C sim/foundation -cf - fetch.py | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C "$base/full_chunks_dec25/worker/final/foundation/expected_C" -cf - checkpoint.sha256 | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_foundation -cf - stage.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_mechanism -cf - public_runtime.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism -xf -'
"${host[@]}" 'set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq libegl1 libgl1 libgles2 rsync; command -v uv'
"${host[@]}" 'cd /workspace/mechanism; bash public_runtime.sh' > "$root/simulator_setup.log" 2>&1 &
simulator=$!
"${host[@]}" 'bash /workspace/mechanism/pi_code/stage.sh' > "$root/openpi_setup.log" 2>&1 &
openpi=$!
wait "$simulator"
wait "$openpi"

