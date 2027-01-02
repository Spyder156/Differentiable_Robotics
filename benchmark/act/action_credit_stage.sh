#!/usr/bin/env bash
set -euo pipefail
act_root=/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act
drain_at=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["deadline_epoch"])-2100)' "$act_root/worker/clock.json")
test ! -e "$act_root/worker/retired.json"
tar -C benchmark/act -cf - action_credit.py action_credit_fit.py action_credit_protocol.json |
    bash benchmark/act/host.sh 'mkdir -p /workspace/standard_act/action_credit/{code,logs} && tar --no-same-owner -C /workspace/standard_act/action_credit/code -xf -'
bash benchmark/act/host.sh "cd /workspace/standard_act/action_credit; nohup flock -n queue.lock env PYTHONPATH=/workspace/standard_act/volume/code:/workspace/standard_act/followup/code:/workspace/standard_act/wide/code:/workspace/standard_act/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/standard-act/bin/python -u code/action_credit.py --drain-at $drain_at >> logs/action_credit.log 2>&1 </dev/null &"
