#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/fair_motion/workers/flow-expert
read -r host port < <(python3 sim/fair_motion_study/worker.py address flow-expert)
ssh -T -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$base/known_hosts" -p "$port" "root@$host" "$@"

