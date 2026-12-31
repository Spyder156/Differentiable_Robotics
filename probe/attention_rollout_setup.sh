#!/usr/bin/env bash
# Rebuild only the publicly released benchmark and official pi05_libero runtime.
set -euo pipefail
host=(bash "${1:-probe/attention_rollout_host.sh}")
base=/media/raghav/HardDrive1/ActionTokenisation
until "${host[@]}" 'mkdir -p /workspace/mechanism/pi_code /workspace/attention_native/code'; do sleep 4; done
tar -C sim/foundation -cf - fetch.py | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C "$base/full_chunks_dec25/worker/final/foundation/expected_C" -cf - checkpoint.sha256 | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_foundation -cf - stage.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism/pi_code -xf -'
tar -C sim/recovery_integration_mechanism -cf - public_runtime.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism -xf -'
tar -cf - -C "$PWD/sim" sim_server.py sim_client.py -C "$PWD/sim/foundation" openpi_worker.py -C "$PWD/sim/care_motor" foundation_data.py | "${host[@]}" 'tar --no-same-owner -C /workspace/attention_native/code -xf -'
"${host[@]}" 'set -eu; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq libegl1 libgl1 libgles2 rsync; command -v uv; cd /workspace/attention_native; { nohup bash /workspace/mechanism/public_runtime.sh >sim_setup.log 2>&1 </dev/null & }; { nohup bash /workspace/mechanism/pi_code/stage.sh >openpi_setup.log 2>&1 </dev/null & }'
