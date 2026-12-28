#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
dest="$h/long_geometry";rec="$h/actor/worker"
mkdir -p "$dest"
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$dest/verified.json" ]];do
 rsync -rltL --timeout=80 --partial-dir=.incomplete --exclude='data/encoder_v1c/' --exclude='inputs' --exclude='__pycache__' --exclude='*.part' -e "$transport" "root@$host:/workspace/long_geometry/" "$dest" || true
 if [[ -s "$dest/scored.complete" && -s "$dest/fit.complete" ]];then
  bash "$rec/remote.sh" 'cd /workspace/long_geometry && find -L code joint actor protocol.json long_scores.json long_rows.json {reference,even,odd}/{data/multichunk,locks,strong_source,strong_models,strong_native,strong_protocol.json} -type f ! -path "*/__pycache__/*" ! -name "*.pyc" ! -name "*.part" -print0 | sort -z | xargs -0 -r sha256sum' >"$dest/producer_sha256.txt"
  if (cd "$dest" && sha256sum --quiet -c producer_sha256.txt);then
   OPENBLAS_NUM_THREADS=1 python sim/overnight_long_geometry/verify.py "$dest"
  fi
 fi
 if [[ ! -s "$dest/verified.json" ]];then sleep 45;fi
done
