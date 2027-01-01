#!/usr/bin/env bash
set -euo pipefail
dir=/media/raghav/HardDrive1/ActionTokenisation/intention_study/worker
if [[ ! -s "$dir/address" ]]; then
    address=$(AKTOK_WORKER_STUDY=intention python3 sim/attention_resume/worker.py address)
    tmp=$(mktemp "$dir/address.XXXXXX")
    printf '%s\n' "$address" > "$tmp"
    mv "$tmp" "$dir/address"
fi
read -r ip port < "$dir/address"
exec ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$dir/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" "$@"
