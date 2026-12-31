#!/usr/bin/env bash
set -eu
receipt=/media/raghav/HardDrive1/ActionTokenisation/care_study/workers/${AKTOK_CARE_LANE:-foundation}
read -r host port < <(python3 sim/care_foundation/worker.py address)
ssh -T -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$receipt/known_hosts" -p "$port" "root@$host" "$@"
