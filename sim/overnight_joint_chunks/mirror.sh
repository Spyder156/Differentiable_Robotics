#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
rec=$h/overnight_physics_workers/policy
dest=$h/overnight_physics/joint
mkdir -p "$dest"
read -r addr port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -f "$rec/worker_retired.json" ]];do
 rsync -rlt --partial-dir=.incomplete --exclude='data/' --exclude='*.part' --exclude='__pycache__' --timeout=50 -e "$transport" "root@$addr:/workspace/overnight_joint/" "$dest" || true
 sleep 40
done
