#!/usr/bin/env bash
set -euo pipefail
root=$1;py=$2;code=$(dirname "$0");remote=/tmp/aktok_recovery_surprise
host=${AKTOK_MAIN_HOST:?};port=${AKTOK_MAIN_PORT:?};ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=6 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$root"/{early/exposed,late/exposed,{cal,test}/{early,late,receipts},cal/branches}
while [[ ! -s "$root/cal/verified.json" || ! -s "$root/test/prefix_verified.json" ]];do
 rsync -rt --exclude='*.part' --include='/registered.json' --include='/cal/' --include='/test/' --include='/*/early/***' --include='/*/late/***' --include='/*/receipts/***' --include='/*/prefix.complete' --include='/*/branches.complete' --exclude='*' -e "$ssh_cmd" "root@$host:$remote/" "$root/"
 "$py" "$code/expose.py" "$root"
 for s in cal test;do
  v="$root/$s/verified_sensor_queue.json"
  if [[ -s "$v" && ! -f "$root/$s/spool_pruned" ]];then
   $ssh_cmd "root@$host" "cd $remote/$s && python3 -c 'import json,sys,hashlib;from pathlib import Path;v=json.load(sys.stdin);ps=[(Path(stage)/(k+\".npz\"),h) for k,ds in v.items() for stage,h in ds.items()];assert all(p.parent in (Path(\"early\"),Path(\"late\")) and (not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()==h) for p,h in ps);[p.unlink() for p,h in ps if p.exists()]'" < "$v"
   [[ ! -f "$root/$s/prefix_verified.json" ]] || touch "$root/$s/spool_pruned"
  fi
 done
 if [[ -f "$root/cal/branches.complete" && -f "$root/cal/prefix_verified.json" && ! -f "$root/cal/verified.json" ]];then
  rsync -rt --exclude='*.part' -e "$ssh_cmd" "root@$host:$remote/cal/private/" "$root/cal/branches/"
  "$py" "$code/verify.py" "$root" cal
 fi
 sleep 2
done
