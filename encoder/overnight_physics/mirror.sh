#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/camera
read -r ip port <"$h/worker/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$h/material_data" "$h/product_data" "$h/results"
while :; do
  for d in material_data product_data results; do
    rsync -rt --partial --timeout=150 --exclude='*.partial*' --exclude='*.part*' -e "$s" "root@$ip:/workspace/nightcam/$d/" "$h/$d/" || true
  done
  if test -s "$h/results/archive_checksums.json"; then break; fi
  sleep 90
done
