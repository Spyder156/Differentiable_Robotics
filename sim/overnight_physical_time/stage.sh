#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/recovery";out="$h/overnight_physics/physical_time";mkdir -p "$out"
for attempt in {1..120};do
 if addr=$(/usr/bin/python3 artifacts/dec28/workers.py address recovery 2>/dev/null);then
 read -r ip port <<<"$addr"
 if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$rec/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true;then printf '%s\n' "$addr" >"$rec/address";break;fi
 fi;sleep 4
done
src=(bash artifacts/dec28/remote.sh policy);dst=(bash artifacts/dec28/remote.sh recovery)
read -r ip port <"$h/overnight_physics_workers/policy/address"
R=/workspace/physical_time
"${dst[@]}" "mkdir -p $R/{code,actor,inputs,models,logs,locks,native,legacy} && nohup bash -c 'apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 rsync && python -m pip -q install --break-system-packages transformers==5.27.1 scipy h5py && touch $R/packages.ready' </dev/null >$R/logs/install.log 2>&1 &"
tmp=/dev/shm/physical_time_asset_read
"${dst[@]}" "umask 077;mkdir -p $tmp;ssh-keygen -q -t ed25519 -N '' -C physical-time-one-asset-read -f $tmp/key"
"${dst[@]}" "cat >$tmp/known_hosts" <"$h/overnight_physics_workers/policy/known_hosts"
cleanup(){ "${src[@]}" "sed -i '/ physical-time-one-asset-read\$/d' /root/.ssh/authorized_keys" || true;"${dst[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true; }
trap cleanup EXIT
"${dst[@]}" "cat $tmp/key.pub" | "${src[@]}" 'IFS= read -r pub;printf '\''restrict,command="/usr/bin/tar -C /workspace -cf - joint_staging_assets.tar.gz overnight_joint/inputs overnight_joint/actor overnight_joint/code overnight_joint/models overnight_joint/locks overnight_joint/protocol.json overnight_joint/strong_source" %s\n'\'' "$pub" >> /root/.ssh/authorized_keys'
"${dst[@]}" "set -o pipefail;ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$ip transfer | tar --no-same-owner -C /workspace -xf -"
"${dst[@]}" "cd $R && tar --no-same-owner -C / -xzf /workspace/joint_staging_assets.tar.gz && cp -r /workspace/overnight_joint/{actor,inputs} . && mkdir -p data/{encoder_v1c,multichunk/cache};ln -snf /workspace/aktok/encoder_v1c/features_all data/encoder_v1c/features_all;cp /workspace/aktok/multichunk/cache/manifest.json data/multichunk/cache/manifest.json;ln -snf /workspace/overnight_joint/code legacy/code;ln -snf /workspace/overnight_joint/models legacy/models;ln -snf /workspace/overnight_joint/locks legacy/locks;ln -snf /workspace/overnight_joint/protocol.json legacy/protocol.json;touch data.ready"
