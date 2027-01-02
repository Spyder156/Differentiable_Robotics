#!/usr/bin/env bash
set -euo pipefail
remote=(bash sim/libero_backend_v1_pi/host.sh)
"${remote[@]}" 'mkdir -p /workspace/libero_backend_v1/code/{actor,bench} /workspace/libero_backend_v1/logs/bench'
tar -C sim/equal_backends/pi05 --exclude='__pycache__' -cf - . | "${remote[@]}" 'tar --no-same-owner -C /workspace/libero_backend_v1/code/actor -xf -'
tar -C benchmark/pi05 --exclude='__pycache__' -cf - . | "${remote[@]}" 'tar --no-same-owner -C /workspace/libero_backend_v1/code/bench -xf -'
