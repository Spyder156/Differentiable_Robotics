#!/bin/bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/continuity_acquisition
host=root@213.173.110.156
shell="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
mkdir -p "$h"/{result,original_result,logs}
while :; do
  for source in continuity_acquisition continuity_acquisition_original; do
    target=result
    if [[ "$source" == continuity_acquisition_original ]]; then target=original_result; fi
    rsync -rtq --timeout=40 --exclude='*.part' -e "$shell" "$host:/tmp/$source/result/" "$h/$target/" || true
    rsync -rtq --timeout=40 --include='run.log' --include='COMPLETE' --exclude='*' -e "$shell" "$host:/tmp/$source/" "$h/logs/$source/" || true
  done
  if [[ -s "$h/logs/continuity_acquisition_original/COMPLETE" ]] && [[ "$(find "$h/result" -name '*.npz' | wc -l)" -eq 140 ]] && [[ "$(find "$h/original_result" -name '*.npz' | wc -l)" -eq 18 ]]; then break; fi
  sleep 20
done
