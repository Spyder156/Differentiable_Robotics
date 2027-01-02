#!/usr/bin/env bash
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/full_pi_pilot"
read -r ip port < "$h/worker/address"
transport="ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
base="root@$ip:/workspace/full_pi_pilot/"
[[ "${1:-small}" == weights ]] && big=true || big=false
while [[ ! -e "$h/worker/retired.json" ]]; do
 if "$big"; then
   if bash sim/full_pi_pilot/host.sh 'test -d /workspace/full_pi_pilot/outputs/random'; then
      mkdir -p "$h/outputs"
      rsync -rt --rsync-path="bash /workspace/full_pi_pilot/code/job.sh archive rsync" --timeout=120 --partial-dir=.incoming --exclude='*.part' --exclude='*.tmp' --exclude='*optimizer*' --exclude='*resume*' --include='random/***' --include='*/' --include='*.z' --exclude='*' -e "$transport" "${base}outputs/" "$h/outputs/" || true
   fi
 else
   rsync -rt --rsync-path="bash /workspace/full_pi_pilot/code/job.sh archive rsync" --timeout=90 --exclude='*.part' --exclude='*.tmp' --exclude='__pycache__/' --exclude='activity/' --exclude='source/parquet/' --exclude='outputs/random/*/arrays/' --exclude='*/parameters/' --exclude='*resume*' --exclude='*optim*' --include='/source/***' --include='/native/***' --include='/logs/***' --include='/code/***' --include='/outputs/***' --include='/runtime.json' --include='/gpu.txt' --exclude='*' -e "$transport" "$base" "$h/" || true
 fi
 sleep 12
done
