#!/usr/bin/env bash
# Store the executable native sources and public verifier receipts as actually deployed.
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/attention_motor/native
mkdir -p "$h/producer"
bash probe/attention_rollout_host.sh 'set -eu; cd /workspace/attention_native; tar -czf - --exclude=__pycache__ code/' | tar --no-same-owner -C "$h/producer" -xzf -
bash probe/attention_rollout_host.sh 'cat /opt/aktok_openpi_recovery/assets_verified' > "$h/producer/public_checkpoint_verification.txt"
bash probe/attention_rollout_host.sh 'set -eu; /opt/aktok_openpi_recovery/venv/bin/python --version; /opt/aktok_openpi_recovery/venv/bin/python -c "import importlib.metadata as m; print({x:m.version(x) for x in [\"jax\",\"jaxlib\",\"torch\",\"numpy\",\"pillow\"]})"; /opt/aktok_recovery_sim/venv/bin/python --version; /opt/aktok_recovery_sim/venv/bin/python -c "import importlib.metadata as m; print({x:m.version(x) for x in [\"mujoco\",\"robosuite\",\"numpy\",\"pillow\"]})"; nvidia-smi --query-gpu=name,uuid,driver_version --format=csv' > "$h/producer/runtime.txt"
cp sim/recovery_integration_foundation/stage.sh "$h/producer/stage_openpi.sh"
cp sim/recovery_integration_mechanism/public_runtime.sh "$h/producer/stage_libero.sh"
cp /media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25/worker/final/foundation/expected_C/checkpoint.sha256 "$h/producer/checkpoint.sha256"
(cd "$h/producer" && find . -type f ! -name sha256.txt -print0 | sort -z | xargs -0 sha256sum) > "$h/producer/sha256.txt"
