#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/chart";localdir="$h/overnight_physics/camera_chart"
mkdir -p "$localdir";read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -s "$rec/worker_retired.json" ]];do
 rsync -rlt --timeout=90 --partial-dir=.incomplete --exclude='source/cache/' --exclude='source/weights/' --exclude='source/static/data/episodes/' --exclude='*/cache.npy' --exclude='*.part' --exclude='__pycache__/' -e "$transport" "root@$host:/workspace/camera_chart/" "$localdir/" || true
 if [[ -s "$localdir/scored.complete" && -s "$localdir/geometry_scores.json" ]];then
  bash artifacts/dec28/remote.sh chart 'cd /workspace/camera_chart && find code inputs motor actor_runtime bounded wide -type f ! -name "*.pyc" ! -name "*.part" ! -name "cache.npy" ! -path "*/logs/*" ! -path "*/__pycache__/*" -print0 | sort -z | xargs -0 sha256sum && sha256sum calibration.json chart_scores.json geometry_scores.json motor_protocol.json design_source.json' >"$localdir/producer.sha256"
  if (cd "$localdir" && sha256sum --quiet -c producer.sha256);then
   PYTHONPATH="$localdir/code:$localdir/motor:$localdir/actor_runtime" python sim/overnight_chart/verify.py "$localdir"
   until [[ -s "$h/overnight_physics/single_cut/verified.json" ]];do sleep 30;done
   until [[ -s "$h/overnight_physics/dualview/static/verified.json" ]];do sleep 30;done
   python artifacts/dec28/workers.py retire chart
   test -s "$rec/worker_retired.json"
   break
  fi
 fi
 sleep 40
done
