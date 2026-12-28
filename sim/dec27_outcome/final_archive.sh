#!/usr/bin/env bash
set -eu
root=/media/raghav/HardDrive1/ActionTokenisation/dec27_outcome
wire='ssh -o BatchMode=yes -o ConnectTimeout=10 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201'
mkdir -p "$root/coverage" "$root/unified"
while true; do
    rsync -rt --exclude='*.part' -e "$wire" root@213.173.110.156:/workspace/aktok/dec27_coverage/ "$root/coverage/"
    if ssh -o BatchMode=yes -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201 root@213.173.110.156 'test -d /dev/shm/dec27_outcome/unified'; then
        rsync -rt --exclude='*.part' -e "$wire" root@213.173.110.156:/dev/shm/dec27_outcome/unified/ "$root/unified/"
    fi
    if [ -s "$root/unified/complete" ] && [ -s "$root/coverage/complete" ]; then break; fi
    sleep 35
done
