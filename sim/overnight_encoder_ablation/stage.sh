#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/vision";dest=/workspace/encoder_ablation
mkdir -p "$h/overnight_physics/encoder_ablation"
for attempt in {1..90};do
 if address=$(python artifacts/dec28/workers.py address vision 2>/dev/null);then
  read -r addr port <<<"$address"
  if ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$rec/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" true;then echo "$address" >"$rec/address";break;fi
 fi
 sleep 4
done
rem=(bash artifacts/dec28/remote.sh vision)
"${rem[@]}" "mkdir -p $dest/{code,logs,inputs,weights,models,locks,native} /workspace/aktok /workspace/sim /root/.local/share/uv/python"
"${rem[@]}" "nohup bash -c 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -qq -y libegl1 libgl1 libgles2 rsync pigz && python -m pip -q install --break-system-packages transformers==5.27.1 peft scipy scikit-learn h5py && touch $dest/packages.ready' </dev/null >$dest/logs/install.log 2>&1 &"
tar -C "$h/overnight_physics/actor/inputs" -cf - text_clip.npz tasks.json dinov2_base_config.json grasp_state.py sim_client.py sim_server.py server.py native_probe.py | "${rem[@]}" "tar --no-same-owner -xf - -C $dest/inputs"
tar -C "$h/dec27_repr" -cf - design.json | "${rem[@]}" "tar --no-same-owner -xf - -C $dest/inputs"
tar -C "$h/overnight_physics/actor/contrast/inputs" -cf - sensor_pairs.npz | "${rem[@]}" "tar --no-same-owner -xf - -C $dest/inputs"
src=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
tmp=/dev/shm/aktok_paired_camera_transfer
"${src[@]}" "umask 077;mkdir -p $tmp;test -s $tmp/key || ssh-keygen -q -t ed25519 -N '' -C paired-camera-source-one-transfer -f $tmp/key"
"${src[@]}" "cat >$tmp/known_hosts" <"$rec/known_hosts"
cleanup(){
 "${rem[@]}" "sed -i '/ paired-camera-source-one-transfer\$/d' /root/.ssh/authorized_keys" || true
 "${src[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true
}
trap cleanup EXIT
"${src[@]}" "cat $tmp/key.pub" | "${rem[@]}" 'IFS= read -r pub; umask 077; printf '\''restrict,command="cat > /workspace/paired_camera_assets.tar.gz" %s\n'\'' "$pub" >> /root/.ssh/authorized_keys'
"${src[@]}" "set -o pipefail; cd /; comp='gzip -1'; command -v pigz >/dev/null && comp='pigz -p 6 -1'; tar --exclude='*/__pycache__' --exclude='*/.git' -cf - workspace/aktok/frames224/{all_img.npy,all_state.npy,index.json} workspace/aktok/hf/hub/models--facebook--dinov2-base workspace/aktok/hf/hub/blobs/1b/1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065 workspace/aktok/encoder_v1c/features_all workspace/sim/LIBERO workspace/sim/cfg workspace/sim/venv root/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu | \$comp | ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$addr receive"
"${rem[@]}" "set -eo pipefail; cd / && gzip -dc /workspace/paired_camera_assets.tar.gz | tar --no-same-owner -xf - && touch $dest/assets.ready"
