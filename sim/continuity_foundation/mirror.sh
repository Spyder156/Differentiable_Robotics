#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
export AKTOK_WORKER_STUDY=continuity
meta="$h/continuity_workers/clock"
out="$h/continuity_foundation"
read -r addr port < "$meta/address"
transport="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ConnectTimeout=12 -o UserKnownHostsFile=$meta/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while true;do
  if rsync -rlt --partial-dir=.incomplete --exclude='*.part' --exclude='__pycache__' --timeout=60 -e "$transport" "root@$addr:/workspace/continuity_foundation/" "$out/"; then
    if [[ -e "$out/native.complete" ]];then break;fi
  fi
  sleep 25
done
/home/raghav/miniconda3/bin/python sim/continuity_foundation/report.py "$out"
