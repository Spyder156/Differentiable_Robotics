#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/policy"
dest=/workspace/overnight_joint
for attempt in {1..120};do
 if addr=$(python artifacts/dec28/workers.py address policy 2>/dev/null);then
  read -r ip port <<<"$addr"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$rec/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true;then printf '%s\n' "$addr" >"$rec/address";break;fi
 fi
 sleep 4
done
remote=(bash artifacts/dec28/remote.sh policy)
"${remote[@]}" "mkdir -p $dest/{inputs,data,code,actor,logs,models,native,locks}; nohup bash -c 'apt-get update -qq && apt-get install -qq -y libegl1 libgl1 libgles2 rsync && python -m pip -q install transformers==5.27.1 scipy scikit-learn h5py && touch $dest/inputs/packages.ready' </dev/null >$dest/logs/install.log 2>&1 &"
tar -C "$h/dec28_policy/data" -cf - text_clip.npz tasks.json | "${remote[@]}" "tar -C $dest/inputs --no-same-owner -xf -"
tar -C "$h/continuity_control/inputs" -cf - sim_client.py sim_server.py | "${remote[@]}" "tar -C $dest/inputs --no-same-owner -xf -"
tar -C "$h/continuity_control/channels/code" -cf - native_probe.py server.py | "${remote[@]}" "tar -C $dest/inputs --no-same-owner -xf -"
tar -C "$h/dec29_joint_deployment/source/runtime" -cf - grasp_state.py dinov2_base_config.json | "${remote[@]}" "tar -C $dest/inputs --no-same-owner -xf -"
tar -C sim/overnight_attention_actor -cf - actor.py data.py register.py native.py | "${remote[@]}" "tar -C $dest/actor --no-same-owner -xf -"
"${remote[@]}" "tar -C $dest/data --no-same-owner -xf - && touch $dest/inputs/data.ready" <"$h/overnight_physics/actor/data.tar" &
data_pid=$!
"${remote[@]}" "tar -C / --no-same-owner -xzf - && touch $dest/inputs/vision.ready" <"$h/dec28_workers/vision.tar.gz" &
vision_pid=$!
"${remote[@]}" "tar -C / --no-same-owner -xzf - && touch $dest/inputs/sim.ready" <"$h/dec28_workers/sim.tar.gz" &
sim_pid=$!
wait "$data_pid";wait "$vision_pid";wait "$sim_pid"
