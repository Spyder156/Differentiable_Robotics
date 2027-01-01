#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r ip port < "$h/worker/address"
sshopts="ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$h/return"
while [[ ! -f "$h/return/all_weights_lock.json" ]];do
    rsync -rt --timeout=45 --exclude='*.part' --exclude='*.lock' --exclude='all_weights_lock.json' -e "$sshopts" "root@$ip:/workspace/intention_study/return/" "$h/return/" || true
    if bash sim/intention_study/host.sh 'test -f /workspace/intention_study/return/all_weights_lock.json';then
        rsync -rt --timeout=45 --exclude='*.part' --exclude='*.lock' -e "$sshopts" "root@$ip:/workspace/intention_study/return/" "$h/return/"
    fi
    sleep 20
done
