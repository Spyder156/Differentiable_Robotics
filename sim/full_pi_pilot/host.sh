#!/usr/bin/env bash
set -euo pipefail
scope="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/full_pi_pilot/worker"
if ! [[ -s "$scope/address" ]]; then
  address=$(python3 sim/full_pi_pilot/worker.py address)
  temp=$(mktemp "$scope/address.XXXXXX")
  printf '%s\n' "$address" > "$temp"
  mv "$temp" "$scope/address"
fi
read -r ip port < "$scope/address"
socket_dir="/tmp/aktok-full-pi-control-$UID"
install -d -m 700 "$socket_dir"
exec ssh -T -o ControlMaster=auto -o ControlPersist=900 -o "ControlPath=$socket_dir/session" -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$scope/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" "$@"
