#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
receipt="$h/overnight_physics_workers/clock"
rem=(bash artifacts/dec28/remote.sh clock)
for attempt in {1..120};do
 if address=$(python artifacts/dec28/workers.py address clock 2>/dev/null);then
  read -r addr port <<<"$address"
  if ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$receipt/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" true;then printf '%s\n' "$address" >"$receipt/address";break;fi
 fi
 sleep 4
done
remdir=/workspace/overnight_clock
"${rem[@]}" "mkdir -p $remdir/code /workspace/aktok/multichunk/code /workspace/dec28/clock /root/.local/share/uv/python"
"${rem[@]}" 'nohup bash -c "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 zstd rsync && python -m pip install --break-system-packages -q transformers==5.27.1 scipy==1.18.1 scikit-learn h5py threadpoolctl && touch /workspace/overnight_clock/python.ready" </dev/null >/tmp/physics-system.log 2>&1 &'
foundation=/workspace/aktok/multichunk/foundation
"${rem[@]}" "mkdir -p $foundation/code $foundation/expected_C"
tar -C "$h/full_chunks_dec25/worker/final/foundation" -cf - expected_C code protocol.json | "${rem[@]}" "tar -C $foundation --no-same-owner -xf -"
tar -C sim/foundation -cf - stage_second_host.sh | "${rem[@]}" "tar -C $foundation --no-same-owner -xf - && cd $foundation && (nohup bash stage_second_host.sh </dev/null >stage.log 2>&1 &)"
tar -C "$h/multichunk" -cf - code | "${rem[@]}" 'tar -C /workspace/aktok/multichunk --no-same-owner -xf -'
tar -C "$h/dec28_clock" --exclude=__pycache__ --exclude=.git -cf - authors/src code | "${rem[@]}" 'tar -C /workspace/dec28/clock --no-same-owner -xf -'
tar -C sim/dec29_path_clock -cf - path_model.py camera.py | "${rem[@]}" "tar -C $remdir/code --no-same-owner -xf -"
tar -C probe -cf - grasp_state.py dinov2_base_config.json | "${rem[@]}" "tar -C $remdir/code --no-same-owner -xf -"
tar -C sim/continuity_foundation -cf - components_server.py | "${rem[@]}" "tar -C $remdir/code --no-same-owner -xf -"
tar -C sim -cf - sim_client.py | "${rem[@]}" "tar -C $remdir/code --no-same-owner -xf -"
src=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
dir=/tmp/aktok_overnight_clock_transfer
"${src[@]}" "mkdir -p $dir; umask 077; test -e $dir/key || ssh-keygen -q -t ed25519 -N '' -C overnight-physics-clock-one-transfer -f $dir/key"
"${src[@]}" "cat >$dir/known_hosts" <"$receipt/known_hosts"
"${src[@]}" "cat $dir/key.pub" | "${rem[@]}" 'IFS= read -r pub; umask 077; printf '\''restrict,command="cat > /workspace/overnight_clock/assets.tar.gz" %s\n'\'' "$pub" >> /root/.ssh/authorized_keys'
cleanup() {
 "${rem[@]}" "sed -i '/ overnight-physics-clock-one-transfer\$/d' /root/.ssh/authorized_keys" || true
 "${src[@]}" "test ! -e $dir/key || unlink $dir/key" || true
}
trap cleanup EXIT
"${src[@]}" "set -o pipefail; cd /; tar --exclude='*/__pycache__' --exclude='*/.git' -cf - workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt workspace/aktok/tasks.json workspace/aktok/text_clip.npz workspace/sim/LIBERO workspace/sim/cfg workspace/sim/venv root/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu | gzip -1 | ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$dir/known_hosts -i $dir/key -p $port root@$addr receive"
"${rem[@]}" 'gzip -t /workspace/overnight_clock/assets.tar.gz && tar -C / --no-same-owner -xzf /workspace/overnight_clock/assets.tar.gz && touch /workspace/overnight_clock/assets.ready'
