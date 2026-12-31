#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/attention_motor
root="$base/internal"
read -r host port < "$base/worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$base/worker/known_hosts"
while :;do
    rsync -aq -e "$transport" --include='/fits/***' --include='/native/***' --include='/*.log' --include='/public_tasks.jsonl' --exclude='*' "root@$host:/workspace/attention_internal/" "$root/" || true
    [[ ! -e "$root/native/complete" || ! -e "$root/fits/complete" ]] || break
    sleep 30
done
/home/raghav/miniconda3/bin/python probe/attention_motor_internal_grade.py "$root"
