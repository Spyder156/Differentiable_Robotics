#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
r=(bash sim/stock_act_pair/host.sh)
until "${r[@]}" 'mkdir -p /workspace/stock_act_pair/{source/meta,code,logs,models,cfg}'; do sleep 5; done
tar -cf - -C sim/stock_act_pair network.py data.py train.py bootstrap.sh -C ../recovery_integration_mechanism public_runtime.sh -C .. sim_client.py sim_server.py |
 "${r[@]}" 'cd /workspace/stock_act_pair/code; tar --no-same-owner -xf -'
sed 's@/workspace/full_pi_pilot/source@/workspace/stock_act_pair/source@g' sim/full_pi_pilot/prepare.py |
 "${r[@]}" 'cat >/workspace/stock_act_pair/code/prepare_public.py'
tar -cf - -C "$h/equal_backends/source" episodes.json | "${r[@]}" 'cd /workspace/stock_act_pair/source && tar --no-same-owner -xf -'
tar -cf - -C "$h/data/libero_subset/meta" tasks.jsonl | "${r[@]}" 'cd /workspace/stock_act_pair/source/meta && tar --no-same-owner -xf -'
"${r[@]}" 'cd /workspace/stock_act_pair; (nohup bash code/bootstrap.sh </dev/null >logs/bootstrap.log 2>&1 &)'
