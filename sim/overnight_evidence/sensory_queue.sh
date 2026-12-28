#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until [[ -f models/prefix_all_s33.json && -f features.complete ]];do sleep 15;done
python -u code/sensory_split.py >>logs/sensory_split.log 2>&1
