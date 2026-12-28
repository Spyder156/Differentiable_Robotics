#!/usr/bin/env bash
set -eu
receipt=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/evidence/worker
read -r addr port < "$receipt/address"
exec ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$receipt/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" "$@"
