#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation
d="$h/overnight_physics/evidence"
w="$d/worker"
read -r ip port < "$w/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
rsync -rtq -e "$conn" sim/overnight_evidence/ "root@$ip:/workspace/evidence/code/"
rsync -rtq -e "$conn" "$d/sources" "$d/protocol.json" "$d/manifest.jsonl" "root@$ip:/workspace/evidence/"
