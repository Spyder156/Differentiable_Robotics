#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/policy";out="$h/overnight_physics/clock_transfer";mkdir -p "$out"
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$out/verified.json" ]];do
 rsync -rlt --timeout=90 --partial-dir=.incomplete --exclude='__pycache__/' --exclude='*.part' --exclude='cache/' -e "$transport" "root@$host:/workspace/clock_transfer/" "$out/" || true
 if [[ -s "$out/scored.complete" && -s "$out/fit.complete" ]];then
  bash artifacts/dec28/remote.sh policy 'cd /workspace/clock_transfer && find native models code -type f ! -name "*.pyc" ! -name "*.part" -print0 | sort -z | xargs -0 sha256sum && sha256sum protocol.json transfer_scores.json transfer_rows.json prefixes.json' >"$out/producer.sha256"
  if (cd "$out" && sha256sum --quiet -c producer.sha256);then
   python sim/overnight_clock_transfer/verify.py "$out"
  fi
 fi
 if [[ ! -s "$out/verified.json" ]];then sleep 40;fi
done
