#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
root=/media/raghav/HardDrive1/ActionTokenisation
base="$root/dec29_workers/clock"
read -r ip port < "$base/address"
ss="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$base/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
r="$root/dec29_command_feedback"
sync_output(){ rsync -rlt --partial-dir=.partial --timeout=100 --exclude='*.tmp' --exclude='*.part' --exclude='__pycache__/' -e "$ss" "root@$ip:/workspace/dec29_command_feedback/" "$r/"; }
while :;do
    if ! sync_output;then sleep 15;continue;fi
    if [[ -s "$r/study.complete" ]];then
        bash artifacts/dec28/remote.sh clock 'cd /workspace/dec29_command_feedback && sha256sum windows.npz offline.json native_results.json models/*.pt models/*.json native/*.npz code/*.py' >"$base/command_feedback_digests.part"
        if (cd "$r" && sha256sum --quiet -c "$base/command_feedback_digests.part");then
            mv "$base/command_feedback_digests.part" "$base/command_feedback_digests.txt"
            date -u >"$base/additional_work.verified";break
        fi
    fi
    sleep 85
done
