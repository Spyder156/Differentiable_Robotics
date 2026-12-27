#!/bin/bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation/dec28_segmental
mkdir -p "$h/results"
ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p 28201"
while [[ ! -e "$h/window_closed" ]];do
 if rsync -rtq --timeout=120 --exclude='*.part' -e "$ssh_cmd" root@213.173.110.156:/tmp/aktok28-segmental/results/ "$h/results/";then
  rsync -rtq --timeout=120 -e "$ssh_cmd" root@213.173.110.156:/tmp/aktok28-segmental/train.log root@213.173.110.156:/tmp/aktok28-segmental/native.log "$h/" || true
  if [[ -s "$h/results/native.complete" && -s "$h/results/metric/inertia.complete" && -s "$h/results/metric/raw.complete" && -s "$h/results/execution/signed.complete" && -s "$h/results/execution/direct.complete" ]];then break;fi
 fi
 sleep 40
done
