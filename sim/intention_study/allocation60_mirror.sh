#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
out="$h/allocation60"
read -r address port < "$h/worker/address"
transport="ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=12 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while ! test -s "$out/verified.json"; do
  rsync -rq --timeout=100 --exclude='*.part' --exclude='*.lock' --exclude='cursor.pt' --exclude='__pycache__' -e "$transport" "root@$address:/workspace/intention_study/allocation60/" "$out/" || true
  if [[ -s "$out/finished.json" ]]; then
    /home/raghav/miniconda3/bin/python sim/intention_study/allocation60_score.py "$out" && /home/raghav/miniconda3/bin/python sim/intention_study/allocation60_reader.py "$out" && break
  fi
  sleep 20
done
