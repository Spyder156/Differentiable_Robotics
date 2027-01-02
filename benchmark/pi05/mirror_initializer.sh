#!/usr/bin/env bash
set -euo pipefail
base="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}"
h="$base/libero_backend_v1/pi"
target="$h/outputs/initial_ir";mkdir -p "$target" "$h/benchmark"
exec 7>>"$h/benchmark/initializer_mirror.lock"
flock -n 7 || exit 0
until [[ -s "$target/verified.json" ]];do
    [[ ! -e "$h/archive.stop" && ! -e "$h/worker/retired.json" ]] || exit 0
    sleep 20
done
read -r ip port < "$h/worker/address"
ssh_command="ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -e "$h/archive.stop" && ! -e "$h/worker/retired.json" ]];do
    if rsync -rt --partial-dir=.incoming --timeout=90 --bwlimit=512 \
       --include='*/' --include='*.jax' --include='*.json' --include='*.correction' --exclude='*' \
       --rsync-path='bash /workspace/libero_backend_v1/code/job.sh archive rsync' -e "$ssh_command" \
       "root@$ip:/workspace/libero_backend_v1/outputs/initial_ir/" "$target/";then
        break
    fi
    sleep 15
done
[[ ! -e "$h/archive.stop" ]] || exit 0
python3 benchmark/pi05/restore_initializer.py "$h" "$base/equal_backends/pi05/restore/venv/bin/python"
