#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/dualview"
for attempt in {1..120};do
 if address=$(python artifacts/dec28/workers.py address dualview 2>/dev/null);then
  read -r host port <<<"$address"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$rec/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$host" true;then echo "$address" >"$rec/address";break;fi
 fi
 sleep 4
done
target=(bash artifacts/dec28/remote.sh dualview)
reference=(bash artifacts/dec28/remote.sh chart)
w=/workspace/overnight_dualview
for role in dualview chart;do
 arm=ordered;[[ "$role" == chart ]] && arm=static
 remote=(bash artifacts/dec28/remote.sh "$role")
 "${remote[@]}" "mkdir -p $w/{code,logs,inputs,actor_runtime,source/$arm,source/data/$arm/episodes}"
 src="$h/overnight_physics/encoder_ablation"
 tar -C "$src" -cf - inputs actor_runtime | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
 tar -C "$src" -cf - motor_protocol.json | "${remote[@]}" "cd $w/source && tar --no-same-owner -xf -"
 "${remote[@]}" "cp $w/inputs/design.json $w/source/design.json"
 cat "$src/$arm/data/projections.npz" | "${remote[@]}" "cat >$w/source/$arm/front_projection.npz"
 if [[ "$role" == chart ]];then
  "${remote[@]}" "cp /workspace/camera_chart/source/weights/static.pt $w/source/static/weights.pt"
 else
  cat "$src/weights/$arm.pt" | "${remote[@]}" "cat >$w/source/$arm/weights.pt"
 fi
done
"${target[@]}" "mkdir -p /workspace/sim /root/.local/share/uv/python && { nohup bash -c 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -qq -y libegl1 libgl1 libgles2 rsync pigz && python -m pip -q install --break-system-packages transformers==5.27.1 scipy scikit-learn h5py pillow && touch $w/packages.ready' </dev/null >$w/logs/packages.log 2>&1 & }"
if ! "${target[@]}" "test -f $w/simulator.ready";then
 "${reference[@]}" 'cd / && tar --exclude="*/__pycache__" --exclude="*/.git" -cf - workspace/sim/LIBERO workspace/sim/cfg workspace/sim/venv root/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu | pigz -1 -p 3' | "${target[@]}" 'cd / && gzip -dc | tar --no-same-owner -xf -'
 "${target[@]}" "test -x /workspace/sim/venv/bin/python && touch $w/simulator.ready"
fi
