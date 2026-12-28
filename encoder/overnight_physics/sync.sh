#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/camera
read -r ip port <"$h/worker/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
case "${1:-code}" in
 code) rsync -rt --exclude='__pycache__' -e "$s" encoder/overnight_physics/ "root@$ip:/workspace/nightcam/code/" ;;
 pull) rsync -rt --partial --timeout=90 -e "$s" "root@$ip:/workspace/nightcam/results/" "$h/results/" ;;
 *) exit 2;;
esac
