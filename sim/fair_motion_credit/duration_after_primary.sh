#!/usr/bin/env bash
set -euo pipefail
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
root=/media/raghav/HardDrive1/ActionTokenisation/fair_motion/credit
while [[ ! -f "$root/native/verified.json" || ! -f "$root/onpolicy/confirmation/summary.json" ]]; do sleep 30; done
if [[ ! -f "$root/fullstep/duration/summary.json" ]]; then
    exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/raghav/miniconda3/bin/python -u sim/fair_motion_credit/fullstep_duration.py --run --width 3
fi
