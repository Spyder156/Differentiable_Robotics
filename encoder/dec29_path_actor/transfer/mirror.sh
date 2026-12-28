#!/bin/bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
R="$H/dec29_path_actor/transfer"
W="$H/dec29_workers/policy"
read -r addr port < "$W/address"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$W/known_hosts -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p $port"
while :; do
  if ! rsync -rtq --timeout=40 --exclude='*.part' --exclude='__pycache__' --exclude='*.mutex' --exclude='regimes/*/inputs' --exclude='regimes/*/source' --exclude='regimes/*/code' -e "$SSH" "root@$addr:/workspace/aktok/dec29_path_actor/transfer/" "$R/"; then sleep 15; continue; fi
  if test -s "$R/native.complete" && test "$(find "$R/test" -name '*.npz' | wc -l)" -eq 2352 && test "$(find "$R/receipts" -name '*.json' | wc -l)" -eq 2352; then break; fi
  sleep 20
done
