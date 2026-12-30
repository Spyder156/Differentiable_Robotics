#!/usr/bin/env bash
set -euo pipefail
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
h=/media/raghav/HardDrive1/ActionTokenisation/fair_motion
while [[ ! -f "$h/credit/models/weights_lock.json" || ! -f "$h/curvature_credit/model_lock.json" ]]; do sleep 4; done
if [[ ! -f "$h/credit/fullstep/models/weights_lock.json" ]]; then
    for try in 1 2 3; do
        if env OPENBLAS_NUM_THREADS=1 /home/raghav/miniconda3/bin/python -u sim/fair_motion_credit/fullstep.py --prepare; then exit 0; fi
        sleep 5
    done
    exit 1
fi
