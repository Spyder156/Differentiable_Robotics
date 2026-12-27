#!/bin/bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation
base="$h/dec28_workers/clock"
read -r ip port <"$base/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$base/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while [[ ! -e "$base/worker_retired.json" ]];do
 if rsync -rtq --timeout=120 --exclude=authors/ --exclude=__pycache__/ --exclude='*.part' -e "$transport" "root@$ip:/workspace/dec28/clock/" "$h/dec28_clock/";then
  if [[ -s "$h/dec28_clock/fusion_live.complete" && -s "$h/dec28_clock/continuous/gradient_native.complete" && -s "$h/dec28_clock/continuous/gradients.complete" && -s "$h/dec28_clock/options/native_0.complete" && -s "$h/dec28_clock/options/native_1.complete" && -s "$h/dec28_clock/metric_replication/native_0.complete" && -s "$h/dec28_clock/metric_replication/native_1.complete" && -s "$h/dec28_clock/metric_controls/native_0.complete" && -s "$h/dec28_clock/metric_controls/native_1.complete" && -s "$h/dec28_clock/act_metric/verified.json" ]];then break;fi
 fi
 sleep 45
done
