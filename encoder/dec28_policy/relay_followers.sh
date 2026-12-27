#!/bin/bash
set -euo pipefail
p=/home/raghav/workspace/research-vault-projects/Action-Tokenisation
cd "$p"
h=/media/raghav/HardDrive1/ActionTokenisation
src=root@213.173.110.156
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
dst="$h/dec28_policy/followers"
w="$h/dec28_workers/policy"
read -r ip port < "$w/address"
for name in dino_22 straight_22; do
  until ssh -o BatchMode=yes -o ConnectTimeout=10 -i "$key" -p 28201 "$src" "test -s /dev/shm/dec28_policy/followers/$name.json"; do sleep 15; done
  for ext in pt json; do
    rsync -rt -e "ssh -o BatchMode=yes -i $key -p 28201" "$src:/dev/shm/dec28_policy/followers/$name.$ext" "$dst/"
    rsync -rt -e "ssh -o UserKnownHostsFile=$w/known_hosts -o BatchMode=yes -i $key -p $port" "$dst/$name.$ext" "root@$ip:/workspace/aktok/dec28_policy/followers/"
  done
done
