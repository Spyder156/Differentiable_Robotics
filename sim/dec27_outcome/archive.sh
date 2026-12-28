#!/usr/bin/env bash
set -eu
root=/media/raghav/HardDrive1/ActionTokenisation/dec27_outcome
remote=root@213.173.110.156:/dev/shm/dec27_outcome/
while true; do
    rsync -rt --exclude='*.part' -e 'ssh -o BatchMode=yes -o ConnectTimeout=10 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201' "$remote" "$root/"
    for panel in repr_native repr_corrected; do
        if test -s "$root/$panel/lock.json"; then python sim/dec27_outcome/native_summary.py "$root/$panel"; fi
    done
    if test -s "$root/repr_corrected/complete" && test -s "$root/extra/followup_fresh.json"; then break; fi
    sleep 45
done
