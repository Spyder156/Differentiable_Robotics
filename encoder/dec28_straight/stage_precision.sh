#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
src="$base/dec28_straight/precision_physical"
node="$base/dec28_workers/vision"
read -r address port < "$node/address"
dst="root@$address:/workspace/aktok/dec28_straight/precision_physical"
con="ssh -o BatchMode=yes -o UserKnownHostsFile=$node/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
rsync -rt -e "$con" "$src/protocol.json" "$dst/"
while [[ ! -s "$src/native_capture.json" ]];do
    rsync -rt --exclude '*.partial' -e "$con" "$src/scenes/" "$dst/scenes/"
    sleep 12
done
rsync -rt -e "$con" "$src/scenes/" "$dst/scenes/"
rsync -rt -e "$con" "$src/native_capture.json" "$dst/"

