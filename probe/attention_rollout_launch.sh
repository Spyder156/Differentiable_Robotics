#!/usr/bin/env bash
set -euo pipefail
stage=$1;width=$2;port=$3;h=/media/raghav/HardDrive1/ActionTokenisation/attention_motor/native
r=/workspace/attention_native
host=(bash probe/attention_rollout_host.sh)
python probe/attention_rollout_jobs.py "$stage"
tar -C "$h/manifests" -cf - "$stage.json" | "${host[@]}" "mkdir -p $r/manifests; tar --no-same-owner -C $r/manifests -xf -"
"${host[@]}" "cd $r; nohup bash code/attention_rollout_batch.sh $stage $width $port >$stage.log 2>&1 </dev/null &"
