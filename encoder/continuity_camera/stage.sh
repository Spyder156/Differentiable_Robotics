#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity_encoder
h=/media/raghav/HardDrive1/ActionTokenisation
dest="$h/continuity_camera";worker="$h/continuity_encoder_workers/vision"
mkdir -p "$dest"
for i in {1..80};do
    if address=$(/usr/bin/python3 artifacts/dec28/workers.py address vision 2>/dev/null);then
        read -r ip port <<<"$address"
        if ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$worker/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true;then echo "$address" > "$worker/address";break;fi
    fi
    sleep 3
done
test -s "$worker/address"
r=(bash artifacts/dec28/remote.sh vision)
"${r[@]}" 'mkdir -p /workspace/continuity_camera/{shards,code,models,cache} /tmp/continuity-camera-hidden; (nohup bash -c "apt-get update -qq && apt-get install -y -qq rsync && python -m pip install --break-system-packages -q transformers==5.27.1 && touch /workspace/continuity_camera/env.ready" </dev/null >/workspace/continuity_camera/install.log 2>&1 &)'
until "${r[@]}" 'command -v rsync >/dev/null';do sleep 4;done
s="ssh -o BatchMode=yes -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o ConnectTimeout=12 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
d="root@$ip:/workspace/continuity_camera"
copy(){ for i in {1..10};do if rsync -rt --partial --timeout=60 -e "$s" "$@";then return;fi;sleep 4;done;return 1; }
copy "$h/dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt" "$h/dec28_policy/data/text_clip.npz" "$h/dec28_policy/data/tasks.json" "$d/"
copy "$h/dec29_joint_pixels/code/grasp_state.py" "$h/dec29_joint_pixels/code/dinov2_base_config.json" "$d/code/"
copy "$h/dec29_joint_pixels/shards/" "$d/shards/"
"${r[@]}" 'touch /workspace/continuity_camera/shards.ready'
