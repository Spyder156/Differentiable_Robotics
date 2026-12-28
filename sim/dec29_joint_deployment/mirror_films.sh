#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/dec29_workers/recovery";localroot="$h/dec29_joint_deployment"
read -r addr port <"$rec/address"
sshcmd="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -s "$localroot/films.complete" ]]; do
    rsync -rt --timeout=45 -e "$sshcmd" --include=/films --include=/films/*.webp --include=/films.complete --exclude='*' "root@$addr:/workspace/dec29_joint_deployment/" "$localroot/" || true
    sleep 20
done
