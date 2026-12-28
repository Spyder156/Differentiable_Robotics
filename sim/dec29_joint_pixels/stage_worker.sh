#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/dec29_workers/recovery"
remote=(bash artifacts/dec28/remote.sh recovery)
for attempt in {1..100};do
    if addr=$(python artifacts/dec28/workers.py address recovery 2>/dev/null); then
        read -r ip port <<<"$addr"
        if ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$r/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true; then
            printf '%s\n' "$addr" >"$r/address"
            break
        fi
    fi
    sleep 4
done
test -s "$r/address"
"${remote[@]}" 'mkdir -p /workspace/dec29_joint_pixels/{shards,parents,code} && (nohup bash -c "apt-get update -qq && apt-get install -y -qq rsync && python -m pip install --break-system-packages -q transformers==5.27.1 && touch /workspace/dec29_joint_pixels/env.ready" </dev/null >/workspace/dec29_joint_pixels/install.log 2>&1 &)'
until "${remote[@]}" 'which rsync >/dev/null';do sleep 4;done
read -r ip port <"$r/address"
ss="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$r/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
dest="root@$ip:/workspace/dec29_joint_pixels"
copy(){ for i in {1..12};do if rsync -rlt --partial-dir=.partial --timeout=70 -e "$ss" "$@";then return;fi;sleep 2;done;return 1; }
copy "$h/dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt" "$h/dec29_workers/cache/vision/workspace/aktok/text_clip.npz" "$dest/"
copy "$h"/dec29_path_demo/models/full_coverage_*.pt "$dest/parents/"
for t in $(seq 0 39);do
    f="$h/dec29_joint_pixels/shards/task_$t.npz"
    until [[ -s "$f" ]];do sleep 3;done
    copy "$f" "$dest/shards/"
done
"${remote[@]}" 'date -u >/workspace/dec29_joint_pixels/input.complete'
