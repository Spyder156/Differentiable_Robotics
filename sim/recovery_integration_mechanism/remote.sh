#!/usr/bin/env bash
set -euo pipefail
w=/media/raghav/HardDrive1/ActionTokenisation/recovery_integration/mechanism/worker
read -r ip port < "$w/address"
opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$w/known_hosts" -o ConnectTimeout=12 -o ServerAliveInterval=8 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port")
case "$1" in
    exec) shift; exec ssh "${opts[@]}" "root@$ip" "$@" ;;
    push) exec rsync -Lrt --partial --timeout=100 -e "ssh ${opts[*]}" "$2" "root@$ip:/workspace/mechanism/$3" ;;
    pull) exec rsync -rt --partial --timeout=100 --exclude='*.part' -e "ssh ${opts[*]}" "root@$ip:/workspace/mechanism/$2" "$3" ;;
    *) exit 2 ;;
esac
