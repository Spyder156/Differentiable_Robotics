#!/bin/bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation/continuity_pose
W=/tmp/continuity_pose
remote=root@213.173.110.156
shell="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
mkdir -p "$H"/{native,receipts,logs,code,heads}
while :; do
  rsync -rtq --timeout=40 --exclude='*.part' -e "$shell" "$remote:$W/outbox/" "$H/native/" || true
  rsync -rtq --timeout=40 --exclude='*.part' -e "$shell" "$remote:$W/receipts/" "$H/receipts/" || true
  rsync -rtq --timeout=40 --exclude='*.part' -e "$shell" "$remote:$W/logs/" "$H/logs/" || true
  rsync -rtq --timeout=40 --include='calibration.json' --include='native_lock.json' --include='COMPLETE' --exclude='*' -e "$shell" "$remote:$W/" "$H/" || true
  mkdir -p "$H/templates"
  rsync -rtq --timeout=40 --exclude='*.part' -e "$shell" "$remote:$W/templates/" "$H/templates/" || true
  if [[ -s "$H/COMPLETE" ]] && [[ "$(find "$H/native" -name '*.npz' | wc -l)" -eq 44 ]] && [[ "$(find "$H/receipts" -name '*.json' | wc -l)" -eq 44 ]]; then break; fi
  sleep 20
done
