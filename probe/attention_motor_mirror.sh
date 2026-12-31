#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/attention_motor
read -r host port < "$root/worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$root/worker/known_hosts"
for dir in fit goal_fit; do mkdir -p "$root/$dir"; done
while [[ ! -f "$root/fit/complete" || ! -f "$root/goal_fit/complete" ]]; do
    for dir in fit goal_fit; do
        rsync -aq --exclude='*.tmp' -e "$transport" "root@$host:/workspace/attention_motor/$dir/" "$root/$dir/" || true
    done
    sleep 4
done
for file in fit.log goal_fit.log; do
    rsync -aq -e "$transport" "root@$host:/workspace/attention_motor/$file" "$root/$file"
done
