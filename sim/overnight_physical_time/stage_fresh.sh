#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
receipt="$h/overnight_physics_workers/recovery";bundle="$h/overnight_physics/physical_time/fresh_replication"
read -r ip port < "$receipt/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
env AKTOK_WORKER_STUDY=overnight_physics bash artifacts/dec28/remote.sh recovery 'mkdir -p /workspace/physical_time/fresh_replication'
rsync -rt -e "$conn" "$bundle/roster.json" "$bundle/prior_exposure.jsonl" "$bundle/protocol_inventory.txt" "root@$ip:/workspace/physical_time/fresh_replication/"
