#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
rec="$h/overnight_physics_workers/chart";root=/workspace/camera_chart
mkdir -p "$h/overnight_physics/camera_chart"
for attempt in {1..100};do
 if address=$(python artifacts/dec28/workers.py address chart 2>/dev/null);then
  read -r addr port <<<"$address"
  if ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$rec/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$addr" true;then echo "$address" >"$rec/address";break;fi
 fi
 sleep 4
done
target=(bash artifacts/dec28/remote.sh chart)
source=(bash artifacts/dec28/remote.sh vision)
"${target[@]}" "mkdir -p $root/{code,logs,weights,source,motor,actor_runtime,inputs} /workspace/sim /root/.local/share/uv/python"
"${target[@]}" "nohup bash -c 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -qq -y libegl1 libgl1 libgles2 rsync pigz && python -m pip -q install --break-system-packages transformers==5.27.1 scipy scikit-learn h5py pillow && touch $root/packages.ready' </dev/null >$root/logs/install.log 2>&1 &"
if ! "${target[@]}" "test -f $root/source.ready";then
 "${source[@]}" 'cd /workspace/encoder_ablation && tar -cf - cache/static.npy weights/static.pt inputs actor_runtime motor/train_motor.py motor/deploy_motor.py static/data/episodes static/data/design.json static/sensor_pairs.npz pixel_protocol.json' | "${target[@]}" "cd $root/source && tar --no-same-owner -xf -"
 "${source[@]}" 'cd /workspace/aktok/frames224 && tar -cf - index.json all_state.npy' | "${target[@]}" "cd $root/source && tar --no-same-owner -xf -"
 "${target[@]}" "cd $root && cp -a source/inputs/. inputs/ && cp -a source/actor_runtime/. actor_runtime/ && cp source/motor/{train_motor.py,deploy_motor.py} motor/ && touch source.ready"
fi
if ! "${target[@]}" "test -x /workspace/sim/venv/bin/python";then
 "${source[@]}" 'cd / && tar --exclude="*/__pycache__" --exclude="*/.git" -cf - workspace/sim/LIBERO workspace/sim/cfg workspace/sim/venv root/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu | pigz -1 -p 3' | "${target[@]}" 'cd / && gzip -dc | tar --no-same-owner -xf -'
fi
"${target[@]}" "test -x /workspace/sim/venv/bin/python && touch $root/simulator.ready"

