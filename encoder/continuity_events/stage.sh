#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity
r=(bash artifacts/dec28/remote.sh vision)
h=/media/raghav/HardDrive1/ActionTokenisation
"${r[@]}" 'mkdir -p /workspace/continuity_events/{data,code,models,pixels}; apt-get install -y -qq rsync >/tmp/continuity-rsync.log 2>&1 || (apt-get update -qq && apt-get install -y -qq rsync >/tmp/continuity-rsync.log 2>&1)'
read -r ip port <"$h/continuity_workers/vision/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$h/continuity_workers/vision/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
dst="root@$ip:/workspace/continuity_events"
copy(){ for i in {1..10};do if rsync -rt --partial --timeout=45 -e "$s" "$@";then return;fi;sleep 3;done;return 1; }
copy "$h/dec28_straight/episodes.tar" "$dst/data/"
copy "$h/dec28_policy/data/text_clip.npz" "$h/dec28_policy/data/tasks.json" "$dst/data/"
"${r[@]}" 'cd /workspace/continuity_events/data && tar --no-same-owner -xf episodes.tar && touch ready'
copy "$h/dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt" "$dst/pixels/"
copy "$h/dec29_joint_pixels/code/grasp_state.py" "$h/dec29_joint_pixels/code/dinov2_base_config.json" "$dst/code/"
copy "$h/dec29_joint_pixels/shards"/task_{0..9}.npz "$dst/pixels/"
"${r[@]}" 'cd /workspace/continuity_events && python -m pip install --break-system-packages -q transformers==5.27.1 >pixels/install.log 2>&1 && touch pixels/ready'
