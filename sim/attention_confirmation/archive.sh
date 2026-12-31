#!/usr/bin/env bash
set -euo pipefail
dir=/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation
read -r host port <"$dir/worker/address"
ssh_opts="ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$dir/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
src="root@$host:/workspace/attention_confirmation/"
copy(){ rsync -rt --partial --exclude='*.part' --include='/native/***' --include='/cameras/***' --include='/fit/***' --include='/*.json' --include='/*.log' --exclude='*' -e "$ssh_opts" "$src" "$dir/"; }
while [[ ! -f "$dir/complete.json" ]];do
    if ! copy;then sleep 10;continue;fi
    if [[ ! -f "$dir/complete.json" ]];then sleep 50;fi
done
copy
python3 sim/attention_confirmation/score.py
bash sim/attention_confirmation/host.sh 'cd /workspace/attention_confirmation && find native cameras fit -type f \( -name "*.npz" -o -name "*.pt" -o -name "*.json" -o -name "*.alias" \) -print0 | sort -z | xargs -0 sha256sum' >"$dir/producer.sha256"
(cd "$dir" && sha256sum --quiet -c producer.sha256)
python3 sim/attention_confirmation/worker.py retire
