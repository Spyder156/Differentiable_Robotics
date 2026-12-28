#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
source=(bash artifacts/dec28/remote.sh policy)
dest=(bash "$h/overnight_physics/actor/contrast/worker/remote.sh")
rec="$h/overnight_physics_workers/policy"
read -r ip port <"$rec/address"
tmp=/dev/shm/aktok_cross_goal_source
"${dest[@]}" "umask 077;mkdir -p $tmp;test -f $tmp/key || ssh-keygen -q -t ed25519 -N '' -C crossed-goals-one-transfer -f $tmp/key"
"${dest[@]}" "cat >$tmp/known_hosts" <"$rec/known_hosts"
cleanup(){
 "${source[@]}" "sed -i '/ crossed-goals-one-transfer\$/d' /root/.ssh/authorized_keys" || true
 "${dest[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true
}
trap cleanup EXIT
files=(code/{joint.py,native_joint.py,protocol.py} models/{fixed,direct,turn}_{11,22,33}.pt locks/{fixed,direct,turn}_{11,22,33}.json)
"${dest[@]}" "cat $tmp/key.pub" | "${source[@]}" "IFS= read -r pub;umask 077;printf 'restrict,command=\"/usr/bin/tar -C /workspace/overnight_joint -cf - ${files[*]}\" %s\\n' \"\$pub\" >>/root/.ssh/authorized_keys"
"${dest[@]}" "set -eo pipefail; cd /workspace/crossed_goal && ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$ip receive | tar --no-same-owner -xf - && touch staged.ready"
