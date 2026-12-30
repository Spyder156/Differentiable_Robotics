#!/usr/bin/env bash
set -euo pipefail
repo=/home/raghav/workspace/research-vault-projects/Action-Tokenisation
cd "$repo"
h=/media/raghav/HardDrive1/ActionTokenisation/fair_motion
python=/home/raghav/miniconda3/bin/python
for attempt in 1 2 3 4 5; do
    if "$python" -u sim/fair_motion_credit/dispatch.py --phase source --weights "$h/models/fixed_11_2400.pt" --width "${CREDIT_WIDTH:-4}" --port 27840; then
        exec env OPENBLAS_NUM_THREADS=1 "$python" -u sim/fair_motion_credit/evidence.py --phase source --complete
    fi
    sleep 8
done
exit 1
