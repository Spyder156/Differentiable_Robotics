#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
w="$h/continuity_encoder_workers/vision";read -r ip port <"$w/address"
export AKTOK_WORKER_STUDY=continuity_encoder
bash artifacts/dec28/remote.sh vision 'mkdir -p /workspace/continuity_camera/branch_rgb/{counterfactual,precision_physical} /workspace/continuity_camera/physical'
s="ssh -o BatchMode=yes -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o ConnectTimeout=15 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
for d in counterfactual precision_physical;do
  for a in {1..5};do
    if rsync -rt --partial --timeout=90 -e "$s" "$h/dec28_straight/$d/scenes" "$h/dec28_straight/$d/protocol.json" "root@$ip:/workspace/continuity_camera/branch_rgb/$d/"; then break;fi
    if [[ "$a" == 5 ]];then exit 1;fi;sleep 3
  done
done
bash artifacts/dec28/remote.sh vision 'touch /workspace/continuity_camera/branch.ready'
