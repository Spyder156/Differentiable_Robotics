#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
rec="$h/actor/contrast/worker"
dest="$h/goal_binding"
mkdir -p "$dest"
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$dest/verified.json" ]];do
 rsync -rlt --timeout=90 --partial-dir=.incomplete --exclude='*.part' --exclude='logs/physics*' -e "$transport" "root@$host:/workspace/crossed_goal/goals/" "$dest/" || true
 if [[ -s "$dest/scores.json" && -s "$dest/native.complete" ]];then
  bash "$rec/remote.sh" 'cd /workspace/crossed_goal/goals && find native -type f -name "*.npz" -print0 |sort -z|xargs -0 -r sha256sum && sha256sum protocol.json scores.json' >"$dest/producer_sha256.txt"
  if (cd "$dest" && sha256sum --quiet -c producer_sha256.txt);then
   OPENBLAS_NUM_THREADS=1 python sim/overnight_goal_binding/verify.py "$dest"
  fi
 fi
 if [[ ! -s "$dest/verified.json" ]];then sleep 50;fi
done
