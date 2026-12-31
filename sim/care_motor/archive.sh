#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/care_study/motor
read -r host port < "$h/worker/address"
shell="ssh -T -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port -o BatchMode=yes -o ServerAliveInterval=15 -o ConnectTimeout=9 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts"
until [[ -s "$h/direction/verified.json" && -s "$h/stages/verified.json" && -s "$h/consequence/dose_verified.json" ]]; do
  if rsync -az --partial --timeout=90 -e "$shell" --exclude='/parents/' --exclude='/foundation/motor.sock' --exclude='/jit/' --exclude='*.part' --exclude='__pycache__' "root@$host:/workspace/care_motor/" "$h/"; then
    if [[ -e "$h/all.complete" && -e "$h/fit.complete" ]]; then
      [ -s "$h/verified.json" ] || python3 sim/care_motor/score.py "$h"
      if [[ -f "$h/foundation/native.complete" && ! -s "$h/foundation/verified.json" ]]; then python3 sim/care_motor/foundation_score.py "$h/foundation" ; fi
      if [[ -f "$h/direction/native.complete" && ! -s "$h/direction/verified.json" ]]; then python3 sim/care_motor/direction_score.py "$h"; fi
      if [[ -f "$h/stages/complete" && ! -s "$h/stages/verified.json" ]]; then python3 sim/care_motor/stage_score.py "$h"; fi
      for partition in test repeat; do
        if [[ -f "$h/consequence/$partition.complete" && ! -s "$h/consequence/${partition}_verified.json" ]]; then python3 sim/care_motor/consequence_score.py "$h/consequence" "$partition"; fi
      done
      if [[ -f "$h/consequence/dose.complete" && ! -s "$h/consequence/dose_verified.json" ]]; then python3 sim/care_motor/dose_score.py "$h/consequence"; fi
    fi
  fi
  sleep 45
done
