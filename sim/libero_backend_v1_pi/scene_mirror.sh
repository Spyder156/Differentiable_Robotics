#!/usr/bin/env bash
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/libero_backend_v1/pi"
r=/workspace/libero_backend_v1
read -r ip port <"$h/worker/address"
transport="ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -o ControlMaster=auto -o ControlPath=/tmp/aktok-libero-backend-v1-pi-control-$UID/session -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$h/native/scenes_v2" "$h/extension"
while [[ ! -e "$h/worker/retired.json" ]]; do
    rsync -rt --timeout=45 --exclude='*.tmp' --exclude='*.lock' -e "$transport" "root@$ip:$r/native/scenes_v2/" "$h/native/scenes_v2/" || true
    rsync -rt --timeout=45 --include='*/' --include='*.json' --include='/rollins_worker/*.npz' --exclude='*' -e "$transport" "root@$ip:$r/extension/" "$h/extension/" || true
    sleep 30
done
