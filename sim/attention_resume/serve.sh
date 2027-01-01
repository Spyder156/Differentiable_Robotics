#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
root=/workspace/attention_native
host=(bash sim/attention_resume/host.sh)
until "${host[@]}" "mkdir -p $root/{models,code}";do sleep 5;done
tar -C "$base/attention_motor/native/producer/code" -cf - sim_checked.py sim_client.py attention_rollout_env.sh attention_rollout_pi.py attention_rollout_start_pi.sh attention_motor.py foundation_data.py | "${host[@]}" "tar --no-same-owner -C $root/code -xf -"
tar -C "$base/attention_motor/goal_fit" -cf - two_11.pt two_11.json | "${host[@]}" "tar --no-same-owner -C $root/models -xf -"
"${host[@]}" 'cd /workspace/attention_native && { nohup bash code/attention_rollout_start_pi.sh >resume_official.log 2>&1 </dev/null & }'
