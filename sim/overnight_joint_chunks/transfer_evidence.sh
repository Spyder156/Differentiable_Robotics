#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
evidence="$h/overnight_physics/evidence/worker"
read -r ip port <"$evidence/address"
source=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o UserKnownHostsFile="$evidence/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip")
target=(bash artifacts/dec28/remote.sh policy)
tmp=/tmp/aktok_pick_transfer_read
root=/workspace/overnight_joint
until "${source[@]}" "test -s /workspace/evidence/mosaic_transfer/complete.json";do sleep 20;done
"${target[@]}" "umask 077;mkdir -p $tmp $root/data/acquisition_transfer;test -f $tmp/key || ssh-keygen -q -t ed25519 -N '' -C policy-read-acquisition-once -f $tmp/key"
"${target[@]}" "cat >$tmp/known_hosts" <"$evidence/known_hosts"
cleanup(){
 "${source[@]}" "sed -i '/ policy-read-acquisition-once\$/d' /root/.ssh/authorized_keys" || true
 "${target[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true
}
trap cleanup EXIT
"${target[@]}" "cat $tmp/key.pub" | "${source[@]}" 'IFS= read -r line; umask 077; printf '\''restrict,command="/usr/bin/tar -C /workspace/evidence/mosaic_transfer -cf - ." %s\n'\'' "$line" >> /root/.ssh/authorized_keys'
"${target[@]}" "set -o pipefail; ssh -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$ip transmit | tar --no-same-owner -xf - -C $root/data/acquisition_transfer"
"${target[@]}" "cd $root/data/acquisition_transfer && python -c 'import hashlib,json,pathlib; p=pathlib.Path(); d=json.loads((p/\"complete.json\").read_text()); assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v[\"sha256\"] for k,v in d[\"files\"].items()); print(d[\"total\"],d[\"payload_bytes\"])' && touch $root/pick_input.complete"
