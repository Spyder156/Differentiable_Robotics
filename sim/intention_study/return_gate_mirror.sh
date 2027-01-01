#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r ip port < "$h/worker/address"
sshopts="ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -f "$h/return_gate/native_complete.json" ]];do
    rsync -rt --timeout=45 --exclude='*.part' --exclude='*.lock' --exclude='native_complete.json' -e "$sshopts" "root@$ip:/workspace/intention_study/return_gate/" "$h/return_gate/" || true
    if bash sim/intention_study/host.sh 'test -s /workspace/intention_study/return_gate/native_complete.json';then
        rsync -rt --timeout=45 --exclude='*.part' --exclude='*.lock' -e "$sshopts" "root@$ip:/workspace/intention_study/return_gate/" "$h/return_gate/"
    fi
    sleep 25
done
