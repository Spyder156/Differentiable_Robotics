#!/usr/bin/env bash
set -euo pipefail
scope="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/stock_act_pair/worker"
if ! [[ -s "$scope/address" ]]; then
  address=$(python3 sim/stock_act_pair/worker.py address)
  temp=$(mktemp "$scope/address.XXXXXX")
  printf '%s\n' "$address" > "$temp"
  mv "$temp" "$scope/address"
fi
read -r ip port < "$scope/address"
exec ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$scope/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" "$@"
