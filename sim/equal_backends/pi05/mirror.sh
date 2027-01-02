#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
worker="$h/full_pi_pilot/worker"
target="$h/equal_backends/pi05"
mkdir -p "$target"
read -r ip port < "$worker/address"
sshopts="ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -s "$target/fit.archived.json" ]];do
  rsync -rt --partial-dir=.transferring --timeout=75 --exclude='*.part' --exclude='resume*' --exclude='*.lock' \
    -e "$sshopts" "root@$ip:/workspace/full_pi_pilot/outputs/" "$target/outputs/" || true
  rsync -rt --timeout=45 -e "$sshopts" "root@$ip:/workspace/full_pi_pilot/logs/actor/" "$target/logs/" || true
  if [[ -f "$worker/retired.json" ]];then break;fi
  sleep 15
done
