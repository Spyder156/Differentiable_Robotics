#!/usr/bin/env bash
# Stage and enqueue only on the already owned ACT worker, after its preceding studies.
set -euo pipefail
home_study=/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act
drain_at=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["deadline_epoch"])-2100)' "$home_study/worker/clock.json")
test ! -e "$home_study/worker/retired.json"
tar -C benchmark/act -cf - volume.py volume_protocol.json volume_score.py | bash benchmark/act/host.sh 'mkdir -p /workspace/standard_act/volume/{code,logs} && tar --no-same-owner -C /workspace/standard_act/volume/code -xf -'
bash benchmark/act/host.sh "cd /workspace/standard_act/volume; nohup flock -n queue.lock env PYTHONPATH=/workspace/standard_act/followup/code:/workspace/standard_act/wide/code:/workspace/standard_act/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/standard-act/bin/python -u code/volume.py --drain-at $drain_at >> logs/volume.log 2>&1 </dev/null &"
