#!/usr/bin/env bash
set -euo pipefail
root=$1;py=$2;code=$(dirname "$0")
remote=/tmp/aktok_recovery_timing
host=${AKTOK_MAIN_HOST:?};port=${AKTOK_MAIN_PORT:?}
ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=6 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
mkdir -p "$root"/{exposed,{cal,test}/{prefix,receipts},cal/branches}
while [[ ! -s "$root/cal/verified.json" || ! -s "$root/test/prefix_verified.json" ]];do
 rsync -rt --exclude='*.part' --include='/registered.json' --include='/cal/' --include='/test/' --include='/*/prefix/***' --include='/*/receipts/***' --include='/*/prefix.complete' --include='/*/branches.complete' --exclude='*' -e "$ssh_cmd" "root@$host:$remote/" "$root/"
 "$py" "$code/expose.py" "$root"
 for split in cal test;do
  receipt="$root/$split/prefix_verified.json"
  if [[ -s "$receipt" && ! -f "$root/$split/spool_pruned" ]];then
   $ssh_cmd "root@$host" "cd $remote/$split && python3 -c 'import json,sys,hashlib;from pathlib import Path;v=json.load(sys.stdin);files=[(Path(\"prefix\")/(k+\".npz\"),h) for k,h in v[\"matched_raw_sensor_sha256\"].items()];assert len(files)==v[\"cases\"] and all(p.parent==Path(\"prefix\") and (not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()==h) for p,h in files);[p.unlink() for p,h in files if p.exists()]'" < "$receipt"
   touch "$root/$split/spool_pruned"
  fi
 done
 if [[ -f "$root/cal/branches.complete" && -s "$root/cal/prefix_verified.json" && ! -f "$root/cal/verified.json" ]];then
  rsync -rt --exclude='*.part' -e "$ssh_cmd" "root@$host:$remote/cal/private/" "$root/cal/branches/"
  "$py" "$code/verify.py" "$root" cal
 fi
 sleep 2
done
