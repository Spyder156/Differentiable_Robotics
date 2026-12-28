#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
root=/workspace/overnight_joint
rec="$h/overnight_physics_workers/policy"
read -r addr port <"$rec/address"
target=(bash artifacts/dec28/remote.sh policy)
source=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
tmp=/tmp/aktok_overnight_joint_relay
"${source[@]}" "umask 077; mkdir -p $tmp; test -f $tmp/key || ssh-keygen -q -t ed25519 -N '' -C overnight-joint-one-transfer -f $tmp/key"
"${source[@]}" "cat >$tmp/known_hosts" <"$rec/known_hosts"
"${source[@]}" "cat $tmp/key.pub" | "${target[@]}" 'IFS= read -r pub; umask 077; printf '\''restrict,command="cat > /workspace/joint_staging_assets.tar.gz" %s\n'\'' "$pub" >> /root/.ssh/authorized_keys'
cleanup() {
 "${target[@]}" "sed -i '/ overnight-joint-one-transfer\$/d' /root/.ssh/authorized_keys" || true
 "${source[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true
}
trap cleanup EXIT
"${source[@]}" "set -o pipefail; cd /; tar --exclude='*/__pycache__' --exclude='*/.git' -cf - workspace/aktok/encoder_v1c/features_all workspace/aktok/multichunk/cache/manifest.json workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt workspace/sim/LIBERO workspace/sim/cfg workspace/sim/venv root/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu | gzip -1 | ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$addr receive"
"${target[@]}" "cd $root && gzip -t /workspace/joint_staging_assets.tar.gz && tar --no-same-owner -C / -xzf /workspace/joint_staging_assets.tar.gz && mkdir -p data/multichunk/cache data/encoder_v1c && ln -s /workspace/aktok/encoder_v1c/features_all data/encoder_v1c/ready_features && if [[ -e data/encoder_v1c/features_all ]];then mv -T data/encoder_v1c/features_all data/encoder_v1c/partial_local_copy;fi && mv -T data/encoder_v1c/ready_features data/encoder_v1c/features_all && cp /workspace/aktok/multichunk/cache/manifest.json data/multichunk/cache/manifest.json && touch inputs/{data,sim,vision}.ready"
