#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/chart";out="$h/overnight_physics/single_cut"
mkdir -p "$out"
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$out/verified.json" ]];do
 rsync -rlt --timeout=90 --partial-dir=.incomplete --exclude='__pycache__/' --exclude='*.part' -e "$transport" "root@$host:/workspace/act_cut/" "$out/" || true
 if [[ -s "$out/scored.complete" ]];then
   bash artifacts/dec28/remote.sh chart 'cd /workspace/act_cut && find native initial inputs models code -type f ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum && sha256sum protocol.json cut_scores.json matched_pairs.json' >"$out/producer.sha256"
   if (cd "$out" && sha256sum --quiet -c producer.sha256);then
    python sim/overnight_clock_transfer/cut_score.py "$out" --verify
   fi
 fi
 if [[ ! -s "$out/verified.json" ]];then sleep 40;fi
done
