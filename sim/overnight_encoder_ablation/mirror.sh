#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/vision"
dest="$h/overnight_physics/encoder_ablation"
mkdir -p "$dest"
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -f "$rec/worker_retired.json" ]]; do
 rsync -rlt --timeout=90 --partial-dir=.incomplete --exclude='token_recall/inputs' --exclude='cache/' --exclude='__pycache__/' --exclude='*.part' -e "$transport" "root@$host:/workspace/encoder_ablation/" "$dest" || true
 sleep 40
done
