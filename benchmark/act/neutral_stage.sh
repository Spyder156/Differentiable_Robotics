#!/usr/bin/env bash
# Same paid ACT worker and already enrolled layouts; no new allocation.
set -euo pipefail
tar -C benchmark/act -cf - neutral_clock.py neutral_protocol.json |
    bash benchmark/act/host.sh 'mkdir -p /workspace/standard_act/neutral_clock/{code,logs} && tar --no-same-owner -C /workspace/standard_act/neutral_clock/code -xf -'
bash benchmark/act/host.sh 'cd /workspace/standard_act/neutral_clock && { nohup flock -n queue.lock env PYTHONPATH=/workspace/standard_act/wide/code:/workspace/standard_act/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/standard-act/bin/python -u code/neutral_clock.py >> logs/neutral.log 2>&1 </dev/null & }'
