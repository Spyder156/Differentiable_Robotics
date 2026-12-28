#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
rec=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics_workers/recovery
until [[ -s $rec/address ]];do sleep 2;done
read -r ip port < "$rec/address";conn="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
rsync -rtq --exclude='__pycache__' -e "$conn" sim/overnight_physical_time/ "root@$ip:/workspace/physical_time/code/"
