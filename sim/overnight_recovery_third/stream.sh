#!/usr/bin/env bash
set -euo pipefail
root=$1
base=/tmp/aktok_recovery_third
host=${AKTOK_MAIN_HOST:?};port=${AKTOK_MAIN_PORT:?}
ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=9 -o ServerAliveInterval=6 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$root"/{exposed,prefix,receipts,logs}
while [[ ! -s "$root/prefix_verified.json" ]];do
 rsync -rt --exclude='*.part' --include='/prefix/***' --include='/receipts/***' --include='/registered.json' --include='/prefix.complete' --exclude='*' -e "$ssh_cmd" "root@$host:$base/" "$root/"
 "$2" "$(dirname "$0")/expose.py" "$root"
 sleep 3
done
