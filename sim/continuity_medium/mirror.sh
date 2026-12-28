#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
out="$base/continuity_medium"
meta="$base/continuity_workers/clock"
read -r addr port < "$meta/address"
transport="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ConnectTimeout=12 -o UserKnownHostsFile=$meta/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$out/native.complete" ]]; do
  rsync -rlt --partial-dir=.incomplete --exclude='*.part' --exclude='clip' --exclude='__pycache__' --timeout=60 -e "$transport" "root@$addr:/workspace/continuity_medium/" "$out/" || true
  if [[ ! -s "$out/native.complete" ]];then sleep 25;fi
done
python sim/continuity_medium/study.py audit "$out"

python sim/continuity_medium/natural_baselines.py audit "$out" "$base/continuity_foundation"
