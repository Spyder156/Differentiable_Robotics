#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
exec ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o UserKnownHostsFile="$h/matched_dual/worker/known_hosts" -o StrictHostKeyChecking=yes -i ~/.runpod/ssh/runpodctl-ssh-key -p 10097 root@203.57.40.110 "$@"
