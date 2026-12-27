#!/bin/bash
set -euo pipefail
R=/media/raghav/HardDrive1/ActionTokenisation/dec28_policy/corrective
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
HOST=root@213.173.110.156
D=/dev/shm/dec28_corrective
mkdir -p "$R"/{native,models,receipts,logs}
while ! test -s "$R/verified.json"; do
  rsync -rtq -e "$RSH" "$HOST:$D/models/" --exclude='joint_*.pt' --exclude='*.part' "$R/models/"
  rsync -rtq -e "$RSH" "$HOST:$D/rows/" --exclude='*.part' "$R/receipts/"
  rsync -rtq -e "$RSH" --exclude='*.part' "$HOST:$D/outbox/" "$R/native/"
  /usr/bin/python3 encoder/dec28_policy/corrective/confirm.py "$R"
  if test -s "$R/.confirmed"; then
    $RSH "$HOST" 'cd /dev/shm/dec28_corrective/outbox && xargs -r -d "\n" rm -f --' < "$R/.confirmed"
  fi
  rsync -rtq -e "$RSH" "$HOST:$D/logs/" --exclude='sim.log' "$R/logs/"
  if $RSH "$HOST" test -s "$D/lock.json"; then rsync -rtq -e "$RSH" "$HOST:$D/lock.json" "$R/"; fi
  if test "$(find "$R/receipts" -name '*.json' | wc -l)" -ge 320 && test "$(find "$R/native" -name '*.npz' | wc -l)" -ge 320; then break; fi
  sleep 10
done
