#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
receipt="$h/overnight_physics_workers/recovery";bundle="$h/overnight_physics/physical_time/fresh_replication/amendment_inputs"
read -r ip port < "$receipt/address";conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
env AKTOK_WORKER_STUDY=overnight_physics bash artifacts/dec28/remote.sh recovery 'mkdir -p /workspace/physical_time/fresh_replication/amendment_inputs'
rsync -rt -e "$conn" "$bundle/" "root@$ip:/workspace/physical_time/fresh_replication/amendment_inputs/"
env AKTOK_WORKER_STUDY=overnight_physics bash artifacts/dec28/remote.sh recovery 'cd /workspace/physical_time; PYTHONPATH=$PWD/code:$PWD/legacy/code:$PWD/actor:$PWD/inputs python code/amend_fresh.py install "$PWD"; cat fresh_replication/amendment_installed.json'
