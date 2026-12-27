#!/bin/bash
set -euo pipefail
hdd=/media/raghav/HardDrive1/ActionTokenisation
worker="$hdd/dec28_workers/policy"
archive="$hdd/dec28_policy"
read -r addr port < "$worker/address"
remote="root@$addr:/workspace/aktok/dec28_policy/"
sshopts="ssh -o BatchMode=yes -o ConnectTimeout=15 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$archive"
rsync -rt --exclude='*.part' --exclude='*.mutex' --exclude='__pycache__' --exclude='sim_*.log' --exclude='data/*/' --exclude='data_slow_partial' --exclude='table' --exclude='reward/transient' --exclude='ema/data' -e "$sshopts" "$remote" "$archive/"
