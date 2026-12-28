#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/evidence
read -r ip port < "$r/worker/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$r/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while :;do
  rsync -rt --partial --timeout=120 --exclude='*.part' --exclude='*.tmp' --exclude='__pycache__' --exclude='/sim.tar.gz' --exclude='/dino' --exclude='/scratch' --exclude='/worker' -e "$conn" "root@$ip:/workspace/evidence/" "$r/" || true
  [[ -f "$r/remote_complete.json" ]] && break
  sleep 28
done
