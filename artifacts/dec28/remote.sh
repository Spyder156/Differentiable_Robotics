#!/usr/bin/env bash
set -euo pipefail
role=$1;shift
case "$role" in vision|recovery|policy|clock|chart|dualview) ;; *) exit 2;; esac
study=${AKTOK_WORKER_STUDY:-dec28}
case "$study" in dec28|dec29|continuity|continuity_encoder|overnight_physics) ;; *) exit 2;; esac
base=/media/raghav/HardDrive1/ActionTokenisation/${study}_workers/$role
read -r addr port < "$base/address"
exec ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o "UserKnownHostsFile=$base/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" "$@"
