#!/usr/bin/env bash
set -eu
source /workspace/attention_native/code/attention_rollout_env.sh
stage=$1;width=$2;port=$3
exec 8>"$stage.lock";flock -n 8 || exit 0
[[ ! -f "$stage.complete" ]] || exit 0
until [[ -S pi.sock ]]; do sleep 2; done
for retry in 1 2 3; do
  pids=();rc=0
  for ((i=0;i<width;i++));do "$py" -u code/attention_rollout_native.py --root "$PWD" --jobs "manifests/$stage.json" --width "$width" --index "$i" --port "$port" >"$stage.$i.log" 2>&1 & pids+=("$!");done
  for pid in "${pids[@]}";do wait "$pid" || rc=1;done
  if [[ $rc == 0 ]];then touch "$stage.complete"; exit 0;fi
  sleep 3
done
exit 1
