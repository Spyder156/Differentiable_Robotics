#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
root="$base/recovery_integration/mechanism"
worker="$root/worker"
for attempt in {1..140}; do
    if python3 sim/recovery_integration_mechanism/worker.py address > "$worker/address.part" 2>/dev/null; then
        mv "$worker/address.part" "$worker/address"
        read -r ip port < "$worker/address"
        opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$worker/known_hosts" -o ConnectTimeout=8 -o ServerAliveInterval=10 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port")
        if ssh "${opts[@]}" "root@$ip" true; then break; fi
    fi
    sleep 3
done
remote=(ssh "${opts[@]}" "root@$ip")
"${remote[@]}" 'mkdir -p /workspace/mechanism/{code,logs,results,inputs}; nohup bash -c "set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq libegl1 libgl1 libgles2 rsync; touch /workspace/mechanism/libs.ready" >/workspace/mechanism/logs/apt.log 2>&1 </dev/null &'
until "${remote[@]}" 'command -v rsync >/dev/null'; do sleep 3; done
transport="ssh ${opts[*]}"
rsync -rt --partial --append-verify -e "$transport" "$base/dec28_workers/sim.tar.gz" "root@$ip:/workspace/mechanism/"
rsync -Lrt -e "$transport" "$base/overnight_physics/encoder_ablation/recovery_surprise/inputs/" "root@$ip:/workspace/mechanism/inputs/"
"${remote[@]}" 'set -e; tar -C / --no-same-owner -xzf /workspace/mechanism/sim.tar.gz; /workspace/sim/venv/bin/python -V; touch /workspace/mechanism/sim.ready'
