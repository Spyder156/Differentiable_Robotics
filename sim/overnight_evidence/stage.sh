#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
w="$h/overnight_physics/evidence/worker"
for n in {1..160}; do
 if a=$(/usr/bin/python3 sim/overnight_evidence/worker.py address 2>/dev/null);then printf '%s\n' "$a" > "$w/address"; if bash sim/overnight_evidence/remote.sh true;then break;fi;fi
 sleep 4
done
read -r ip port < "$w/address"
remote=(bash sim/overnight_evidence/remote.sh)
"${remote[@]}" 'mkdir -p /workspace/evidence/{code,sources,data,models,logs}; chmod 755 /workspace/evidence; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'
"${remote[@]}" 'nohup bash -c "set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq libegl1 libgl1 libgles2 rsync zstd; pip install --break-system-packages -q scipy scikit-learn; touch /workspace/evidence/libs.ready" >/workspace/evidence/logs/libs.log 2>&1 </dev/null &'
hash=$(sha256sum "$h/dec28_workers/sim.tar.gz" | cut -d' ' -f1)
for n in {1..5}; do
 if rsync --partial --append-verify -rt -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port" "$h/dec28_workers/sim.tar.gz" "root@$ip:/workspace/evidence/sim.tar.gz";then break;fi
 sleep 4
done
"${remote[@]}" "cd /workspace/evidence && echo '$hash  sim.tar.gz' | sha256sum -c - && tar -C / --no-same-owner -xzf sim.tar.gz && touch sim.ready"
