#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
arm=${1:?camera arm}
case "$arm" in ordered) role=dualview;; static) role=chart;; *) exit 2;; esac
h=/media/raghav/HardDrive1/ActionTokenisation
src="$h/overnight_physics/dualview/$arm/source"
rec="$h/overnight_physics_workers/$role"
until [[ -s "$rec/address" ]];do sleep 5;done
read -r addr port <"$rec/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
remote=(bash artifacts/dec28/remote.sh "$role")
w=/workspace/overnight_dualview
until [[ -s "$src/$arm/source_ready.json" ]];do
 if [[ -d "$src" ]];then rsync -rlt --timeout=100 --partial-dir=.incomplete --exclude='*.part' --exclude='source_ready.json' -e "$conn" "$src/" "root@$addr:$w/source/" || true;fi
 sleep 25
done
rsync -rlt --timeout=120 --partial-dir=.incomplete --exclude='*.part' -e "$conn" "$src/" "root@$addr:$w/source/"
"${remote[@]}" "cd $w/source && python -c 'import hashlib,json,pathlib; a=pathlib.Path(\"$arm\"); m=json.loads((a/\"episode_digests.json\").read_text()); assert len(m)==1314; p=pathlib.Path(\"data\")/a/\"episodes\"; assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m.items()); assert (a/\"weights.pt\").stat().st_size>100000000 and (a/\"sensor_pairs.npz\").is_file(); print(len(m),flush=True)' && date -u >$arm/features.ready"
