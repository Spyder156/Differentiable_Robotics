#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
host=(bash benchmark/act/host.sh)
until "${host[@]}" 'mkdir -p /workspace/standard_act/{source/meta,registry,code,logs,models,runs,profiles,return}'; do sleep 4; done
tar -cf - -C benchmark/act prep.py bootstrap.sh -C ../../sim/recovery_integration_mechanism public_runtime.sh -C .. sim_client.py sim_server.py | "${host[@]}" 'cd /workspace/standard_act/code; tar --no-same-owner -xf -'
sed 's@/workspace/full_pi_pilot/source@/workspace/standard_act/source@g' sim/full_pi_pilot/prepare.py | "${host[@]}" 'cat >/workspace/standard_act/code/fetch.py'
tar -cf - -C "$h/libero_backend_v1/registry" episodes.json registration.json held.json source_starts.json | "${host[@]}" 'cd /workspace/standard_act/registry && tar --no-same-owner -xf - && cp episodes.json ../source'
tar -cf - -C "$h/data/libero_subset/meta" tasks.jsonl | "${host[@]}" 'cd /workspace/standard_act/source/meta && tar --no-same-owner -xf -'
"${host[@]}" 'cd /workspace/standard_act; (nohup bash code/bootstrap.sh </dev/null >logs/bootstrap.log 2>&1 &)'
