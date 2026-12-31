#!/usr/bin/env bash
set -euo pipefail
dir=/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation/worker
if [[ ! -s "$dir/address" ]]; then
    python3 sim/attention_confirmation/worker.py address > "$dir/address.part"
    mv "$dir/address.part" "$dir/address"
fi
read -r host port < "$dir/address"
exec ssh -T -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o ServerAliveInterval=15 -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$dir/known_hosts" -p "$port" "root@$host" "$@"
