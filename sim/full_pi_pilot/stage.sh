#!/usr/bin/env bash
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}"
remote=(bash sim/full_pi_pilot/host.sh)
until "${remote[@]}" 'mkdir -p /workspace/full_pi_pilot/{code,source/meta,assets/openpi-cache/big_vision,logs}'; do sleep 4; done
tar -cf - -C sim/full_pi_pilot bootstrap.sh prepare.py install_openpi.sh -C ../recovery_integration_mechanism public_runtime.sh |
 "${remote[@]}" 'tar --no-same-owner -xf - -C /workspace/full_pi_pilot/code'
tar -cf - -C "$h/multichunk/foundation/assets/openpi-cache/big_vision" paligemma_tokenizer.model |
 "${remote[@]}" 'tar --no-same-owner -xf - -C /workspace/full_pi_pilot/assets/openpi-cache/big_vision'
echo "fb62184eaf98a88bbb4c565ed7b9e251c0dcd4d9d29daa2efc20a77729aac9ea  $h/equal_backends/source/episodes.json" | sha256sum -c -
tar -cf - -C "$h/equal_backends/source" episodes.json |
 "${remote[@]}" 'tar --no-same-owner -xf - -C /workspace/full_pi_pilot/source'
tar -cf - -C "$h/data/libero_subset/meta" tasks.jsonl info.json episodes.jsonl |
 "${remote[@]}" 'tar --no-same-owner -xf - -C /workspace/full_pi_pilot/source/meta'
"${remote[@]}" 'cd /workspace/full_pi_pilot && { nohup bash code/bootstrap.sh >logs/setup.log 2>&1 </dev/null & }'
