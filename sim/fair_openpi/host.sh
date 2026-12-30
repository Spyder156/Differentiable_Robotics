#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/fair_motion/workers/pi-mini
read -r host port < <(python3 sim/fair_motion_study/worker.py address pi-mini)
exec ssh -T -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$root/known_hosts" -p "$port" "root@$host" "$@"

