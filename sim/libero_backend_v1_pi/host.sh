#!/usr/bin/env bash
set -euo pipefail
scope="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/libero_backend_v1/pi/worker"
if ! [[ -s "$scope/address" ]]; then
  address=$(python3 sim/libero_backend_v1_pi/worker.py address)
  temp=$(mktemp "$scope/address.XXXXXX")
  printf '%s\n' "$address" > "$temp"
  mv "$temp" "$scope/address"
fi
read -r ip port < "$scope/address"
socket_dir="/tmp/aktok-libero-backend-v1-pi-control-$UID"
install -d -m 700 "$socket_dir"
multiplex=(-o ControlMaster=auto -o ControlPersist=900 -o "ControlPath=$socket_dir/session")
# Keep bulk model bytes off the command, receipt, and experiment-control connection.
if [[ "${1:-}" == "cd /workspace/libero_backend_v1 && bash code/job.sh archive dd if="* ]]; then
  multiplex=(-o ControlMaster=no -o ControlPath=none)
fi
exec ssh -T "${multiplex[@]}" -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$scope/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" "$@"
