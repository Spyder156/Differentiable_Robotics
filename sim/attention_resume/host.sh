#!/usr/bin/env bash
set -eu
dir=/media/raghav/HardDrive1/ActionTokenisation/attention_resume_20270101
if [[ ! -s "$dir/address" ]];then
    address=$(python3 sim/attention_resume/worker.py address)
    printf '%s\n' "$address" >"$dir/address"
fi
read -r host port < "$dir/address"
exec ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$dir/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$host" "$@"
