#!/usr/bin/env bash
set -euo pipefail
role=$1;shift
case "$role" in vision|recovery|policy|clock) ;; *) exit 2;; esac
base=/media/raghav/HardDrive1/ActionTokenisation/dec28_workers/$role
read -r addr port < "$base/address"
exec ssh -o BatchMode=yes -o ConnectTimeout=12 -o "UserKnownHostsFile=$base/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" "$@"
