#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
hdd=/media/raghav/HardDrive1/ActionTokenisation
remote=(bash artifacts/dec28/remote.sh clock)
until [[ -s "$hdd/dec29_workers/clock/address" ]]; do sleep 3; done
"${remote[@]}" 'mkdir -p /workspace/dec28/clock /workspace/dec29_clock/code'
receipt="$hdd/dec29_workers/clock"
read -r addr port <"$receipt/address"
transport="ssh -o BatchMode=yes -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o ConnectTimeout=12 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
for attempt in {1..12};do
    if (cd "$hdd/dec28_clock" && rsync -rlt --partial-dir=.partial --timeout=45 --exclude='.git/' -e "$transport" protocol.json branches_train branches_test branches_val prefixes code authors encoder "root@$addr:/workspace/dec28/clock/");then break;fi
    if [[ "$attempt" == 12 ]];then exit 1;fi
    sleep 2
done
tar -C sim/dec29_path_clock -cf - PROTOCOL.md path_model.py camera.py capture.py native.py launch.sh summarize.py | "${remote[@]}" 'tar -C /workspace/dec29_clock/code --no-same-owner -xf -'
tar -C probe -cf - grasp_state.py dinov2_base_config.json | "${remote[@]}" 'tar -C /workspace/dec29_clock/code --no-same-owner -xf -'
"${remote[@]}" 'cd /workspace/dec29_clock && (nohup bash code/launch.sh >launch.log 2>&1 </dev/null &)'
