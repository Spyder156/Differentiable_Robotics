#!/usr/bin/env bash
set -euo pipefail
r=/workspace/full_pi_pilot
host=(bash sim/full_pi_pilot/host.sh)
"${host[@]}" "mkdir -p $r/{code/actor,outputs,logs/actor}"
tar --exclude='__pycache__' -C sim/equal_backends/pi05 -cf - . | "${host[@]}" "tar --no-same-owner -C $r/code/actor -xf -"
