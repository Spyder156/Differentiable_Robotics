#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r ip port < "$h/worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ServerAliveInterval=12 -o UserKnownHostsFile=$h/worker/known_hosts"
while :;do
 rsync -raq --partial --exclude='*.part' --include='/models/***' --include='/weighting/***' --include='/inputs/***' --include='/logs/train.log' --include='/logs/data.log' --include='/logs/' --include='/code/***' --include='/*.complete' --include='/*ready.json' --exclude='*' -e "$transport" root@"$ip":/workspace/intention_study/ "$h/" || true
 if [[ -s "$h/weighting.complete" ]];then break;fi
 sleep 15
done
