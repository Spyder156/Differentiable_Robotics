#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
worker="$base/dec28_workers/vision"
destination="$base/dec28_straight"
read -r address port < "$worker/address"
ssh_args="ssh -o BatchMode=yes -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
# Simulator captures, RGB frame archive, and source projection data are already present on HDD.
filters=(--exclude=/data/ --exclude=/dino/ --exclude=/sem_data/ --exclude=/assay_data/ --exclude=/caches/ --exclude='*.part' --exclude='*.partial' --exclude='__pycache__/')
if [[ "${1:-}" == cache ]]; then
    rsync -rt -e "$ssh_args" "root@$address:/workspace/aktok/dec28_straight/caches/" "$destination/caches/"
else
    rsync -rt "${filters[@]}" -e "$ssh_args" "root@$address:/workspace/aktok/dec28_straight/" "$destination/"
fi

