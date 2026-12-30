#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
receipt="$base/fair_motion/workers/public-reference"
read -r host port < <(python3 sim/fair_motion_study/worker.py address public-reference)
ssh -T -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$receipt/known_hosts" -p "$port" "root@$host" "$@"

