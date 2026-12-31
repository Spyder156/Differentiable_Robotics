#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
case "${1:?study}" in
  inertia) study=attention_inertia; worker="$base/attention_motor/worker"; flag=();;
  expert) study=attention_expert; worker="$base/attention_expert/worker"; flag=(--expert);;
  *) exit 2;;
esac
root="$base/$study"
read -r host port < "$worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o UserKnownHostsFile=$worker/known_hosts"
while :;do
    rsync -aq -e "$transport" --include='/native/***' --include='/native_params/***' --include='/fit/***' --include='/*.log' --include='/protocol.json' --include='/native_complete.json' --include='/fits_complete.json' --exclude='*' "root@$host:/workspace/$study/" "$root/" || true
    if [[ -s "$root/native_complete.json" ]];then break;fi
    sleep 25
done
/home/raghav/miniconda3/bin/python sim/attention_inertia/score.py "$root" "${flag[@]}" > "$root/native_summary.log"
ssh -p "$port" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o BatchMode=yes -o "UserKnownHostsFile=$worker/known_hosts" "root@$host" "cd /workspace/$study && find native fit -type f -print0 | sort -z | xargs -0 sha256sum" > "$root/source_delivery.sha256"
(cd "$root"; sha256sum --check --status source_delivery.sha256)
date -u > "$root/independent_archive.complete"
