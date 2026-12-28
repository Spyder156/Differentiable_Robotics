#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation
w="$h/overnight_physics/evidence/worker"
read -r ip port < "$w/address"
hub="$h/dec29_workers/cache/vision/workspace/aktok/hf/hub"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
r=/workspace/evidence
bash sim/overnight_evidence/remote.sh "mkdir -p $r/dino $r/language; nohup bash -c 'pip install --break-system-packages -q transformers==4.53.2 safetensors && touch $r/dino.libs' > $r/logs/dino.log 2>&1 </dev/null &"
rsync --append-verify -rt -e "$conn" "$hub/blobs/1b/1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065" "root@$ip:$r/dino/model.safetensors"
rsync -rt -e "$conn" "$hub/models--facebook--dinov2-base/blobs/5df0129f878aa42d71fa74d27a50f382d13ed71e" "root@$ip:$r/dino/config.json"
rsync -rt -e "$conn" "$h/data/tok7_lang_turns_p005/"{tasks.json,text_clip.npz} "root@$ip:$r/language/"
bash sim/overnight_evidence/remote.sh 'touch /workspace/evidence/dino.ready'
