#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
meta="$h/overnight_physics_workers/clock";out="$h/overnight_physics/clock"
until [[ -s "$meta/address" ]];do sleep 4;done
read -r addr port <"$meta/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o UserKnownHostsFile=$meta/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -f "$meta/worker_retired.json" ]];do
 rsync -rlt --partial-dir=.incomplete --exclude='*.part' --exclude='*.tar.gz' --exclude='__pycache__' --exclude='demo_input' --exclude='blobs' --exclude='training_cache' --timeout=55 -e "$transport" "root@$addr:/workspace/overnight_clock/" "$out/" || true
 sleep 35
done
