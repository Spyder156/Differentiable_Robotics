#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
w="$h/overnight_physics/camera/worker"
r=(bash encoder/overnight_physics/remote.sh)
for i in {1..140}; do
  if address=$(/usr/bin/python3 encoder/overnight_physics/worker.py address 2>/dev/null); then
    read -r ip port <<<"$address"
    if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$w/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true; then echo "$address" >"$w/address"; break; fi
  fi
  sleep 3
done
test -s "$w/address"
"${r[@]}" 'mkdir -p /workspace/nightcam/{code,core,shards,source,results,sim_assets}; (nohup bash -c "apt-get update -qq && apt-get install -y -qq rsync zstd libegl1 && python -m pip install --break-system-packages -q transformers==5.27.1 && touch /workspace/nightcam/env.ready" >/workspace/nightcam/install.log 2>&1 </dev/null &)'
until "${r[@]}" 'command -v rsync >/dev/null';do sleep 3;done
s="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
d="root@$ip:/workspace/nightcam"
copy(){ for i in {1..8};do if rsync -rlpt --partial --timeout=60 -e "$s" "$@";then return;fi;sleep 4;done;return 1; }
copy "$h/dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt" "$d/core/"
copy "$h/dec29_joint_pixels/code/grasp_state.py" "$h/dec29_joint_pixels/code/dinov2_base_config.json" "$h/dec28_policy/data/text_clip.npz" "$h/dec28_policy/data/tasks.json" "$h/dec27_repr/projections.npz" "$d/core/"
copy "$h/dec28_straight/episodes.tar" "$d/source/"
"${r[@]}" 'cd /workspace/nightcam/source && mkdir -p compact && tar -xf episodes.tar -C compact && touch compact.ready'
copy "$h/dec29_joint_pixels/shards/" "$d/shards/"
"${r[@]}" 'touch /workspace/nightcam/shards.ready'
for study in counterfactual precision_physical;do
  "${r[@]}" "mkdir -p /workspace/nightcam/$study"
  copy "$h/dec28_straight/$study/protocol.json" "$h/dec28_straight/$study/scenes" "$d/$study/"
done
copy "$h/continuity_camera/native_training/split.json" "$d/core/previous_split.json"
"${r[@]}" 'touch /workspace/nightcam/physics.ready'
copy "$h/dec28_workers/sim.tar.gz" "$d/sim_assets/"
"${r[@]}" 'tar --no-same-owner -xzf /workspace/nightcam/sim_assets/sim.tar.gz -C / && touch /workspace/nightcam/sim.ready'
