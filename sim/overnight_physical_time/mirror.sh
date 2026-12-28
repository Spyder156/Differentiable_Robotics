#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation;rec="$h/overnight_physics_workers/recovery";out="$h/overnight_physics/physical_time";mkdir -p "$out"
until [[ -s "$rec/address" ]];do sleep 4;done
read -r ip port < "$rec/address";conn="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -s "$rec/worker_retired.json" ]];do
 rsync -rt --partial-dir=.incomplete --timeout=90 --exclude='__pycache__' --exclude='*.part' --exclude='/data/' --exclude='/legacy/' --exclude='*/inputs' -e "$conn" "root@$ip:/workspace/physical_time/" "$out/" || true
 [[ ! -s "$out/remote_complete.json" ]] || break
 sleep 33
done
