#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
host=(bash sim/fair_openpi/host.sh)
until "${host[@]}" 'mkdir -p /workspace/mechanism/pi_code /workspace/fair_openpi'; do sleep 4; done
tar -C sim/foundation -cf - fetch.py | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C "$base/full_chunks_dec25/worker/final/foundation/expected_C" -cf - checkpoint.sha256 | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_foundation -cf - stage.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_mechanism -cf - public_runtime.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism -xf -'
tar -C "$base/fair_motion/flow" -cf - episodes.json native_protocol.json | "${host[@]}" 'tar --no-same-owner -C /workspace/fair_openpi -xf -'
tar -C sim/fair_motion_flow -cf - acquire.py | "${host[@]}" 'tar --no-same-owner -C /workspace/fair_openpi -xf -'
tar -cf - -C "$PWD/sim" sim_server.py sim_client.py -C "$PWD/sim/matched_dual_native" stress_server.py -C "$PWD/paper/continuity_acquisition" native_probe.py |
    "${host[@]}" 'tar --no-same-owner -C /workspace/fair_openpi -xf -'
"${host[@]}" 'set -eu; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq libegl1 libgl1 libgles2 rsync; command -v uv; [ -d /workspace/fair_flow ] || ln -s /workspace/fair_openpi /workspace/fair_flow; cd /workspace/fair_openpi; { nohup bash /workspace/mechanism/public_runtime.sh >sim_setup.log 2>&1 </dev/null & }; { nohup bash /workspace/mechanism/pi_code/stage.sh >openpi_setup.log 2>&1 </dev/null & }; { nohup bash -c "until test -e /opt/aktok_openpi_recovery/staged; do sleep 4; done; /opt/aktok_openpi_recovery/venv/bin/python -u acquire.py" >acquire.log 2>&1 </dev/null & }'

