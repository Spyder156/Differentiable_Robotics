#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r address port < "$root/worker/address"
transport="ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=12 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$root/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -s "$root/queue_clock/verified.json" ]]; do
  rsync -rt --timeout=80 --exclude='*.part' --exclude='*.lock' --exclude='__pycache__' --exclude='cursor.pt' --exclude='finished.json' -e "$transport" "root@$address:/workspace/intention_study/queue_clock/" "$root/queue_clock/" || true
  if bash sim/intention_study/host.sh 'test -s /workspace/intention_study/queue_clock/qualified/finished.json && test -s /workspace/intention_study/queue_clock/qualified/exact_replay_complete.json'; then
    rsync -rt --timeout=80 --exclude='*.part' --exclude='*.lock' --exclude='__pycache__' --exclude='cursor.pt' -e "$transport" "root@$address:/workspace/intention_study/queue_clock/" "$root/queue_clock/"
    break
  fi
  sleep 12
done
