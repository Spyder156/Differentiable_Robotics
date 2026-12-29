#!/usr/bin/env bash
# Mirror scientific records, relay only frozen source checkpoints, and retain independent byte receipts.
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=${AKTOK_HDD:-/media/raghav/HardDrive1/ActionTokenisation}
out=$h/overnight_physics/short_holdout
r=$h/overnight_physics_workers/recovery
p=$h/overnight_physics_workers/policy
read -r rip rp < "$r/address";read -r pip pp < "$p/address"
ssh_r="ssh -o BatchMode=yes -o ConnectTimeout=9 -o ServerAliveInterval=6 -o UserKnownHostsFile=$r/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $rp"
ssh_p="ssh -o BatchMode=yes -o ConnectTimeout=9 -o ServerAliveInterval=6 -o UserKnownHostsFile=$p/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $pp"
match=(--exclude='*.part' --exclude='__pycache__' --exclude='inputs' --exclude='features_all')
mkdir -p "$out"/{recovery,policy}
while true;do
 if [[ ! -s "$out/recovery_release.json" ]];then
 rsync -rlt --exclude='*.pt' "${match[@]}" -e "$ssh_r" "root@$rip:/workspace/short_holdout/" "$out/recovery/"
 for fold in 0 1;do
  src="$out/recovery/fold$fold";[[ -f "$src/protocol.json" ]] || continue
  mkdir -p "$src/models"
  rsync -rt -e "$ssh_p" "$src/protocol.json" "root@$pip:/workspace/short_holdout/fold$fold/"
  shopt -s nullglob
  for lock in "$src"/locks/*.json;do
   name=$(basename "$lock" .json)
   mark="$out/relayed_${fold}_${name}";[[ -f "$mark" ]] && continue
   rsync -rt -e "$ssh_r" "root@$rip:/workspace/short_holdout/fold$fold/models/$name.pt" "$src/models/"
   python3 -c 'import hashlib,json,sys;assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()==json.load(open(sys.argv[2]))["weight"]' "$src/models/$name.pt" "$lock"
   rsync -rt -e "$ssh_p" "$src/models/$name.pt" "root@$pip:/workspace/short_holdout/fold$fold/models/"
   rsync -rt -e "$ssh_p" "$lock" "root@$pip:/workspace/short_holdout/fold$fold/locks/"
   touch "$mark"
  done
 done
 if [[ -f "$out/recovery/fit.complete" && $(find "$out" -maxdepth 1 -name 'relayed_*' | wc -l) == 12 ]];then
  python3 "$(dirname "$0")/verify_source.py" "$out"
 fi
 fi
 rsync -rlt --exclude='*.pt' "${match[@]}" -e "$ssh_p" "root@$pip:/workspace/short_holdout/" "$out/policy/"
 [[ ! -f "$out/policy/native.complete" ]] || break
 sleep 12
done
