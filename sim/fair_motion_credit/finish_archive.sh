#!/usr/bin/env bash
set -euo pipefail
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
base=/media/raghav/HardDrive1/ActionTokenisation/fair_motion/credit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/raghav/miniconda3/bin/python
stage=mature
if [[ "${1:-}" == "--replication" ]]; then stage=mature_replication; fi
while [[ ! -f "$base/$stage/verified.json" ]]; do
    if [[ $(date -u +%s) -gt $(date -ud '2026-12-30 17:37:00 UTC' +%s) ]]; then
        echo "The $stage study has no final verification record. Preserve the incomplete status and package the verified earlier cohorts."
        "$py" -u sim/fair_motion_credit/anchor_parity.py
        "$py" -u sim/fair_motion_credit/reader.py
        exec "$py" -u sim/fair_motion_credit/bundle.py
    fi
    sleep 30
done
if [[ "$stage" == "mature_replication" ]] && "$py" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["core_balanced_waves"]!=5)' "$base/$stage/verified.json"; then
    "$py" -u sim/fair_motion_credit/policy_recording.py --replication
fi
"$py" -u sim/fair_motion_credit/anchor_parity.py
"$py" -u sim/fair_motion_credit/reader.py
exec "$py" -u sim/fair_motion_credit/bundle.py --final
