#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/care_study/motor
read -r host port < "$h/worker/address"
shell="ssh -T -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port -o BatchMode=yes -o ServerAliveInterval=15 -o ConnectTimeout=9 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts"
until test -s "$h/verified.json"; do
  if rsync -az --partial --timeout=90 -e "$shell" --exclude='/parents/' --exclude='/jit/' --exclude='*.part' --exclude='__pycache__' "root@$host:/workspace/care_motor/" "$h/"; then
    if [[ -e "$h/all.complete" && -e "$h/fit.complete" ]]; then
      python3 sim/care_motor/score.py "$h" && break
    fi
  fi
  sleep 45
done
