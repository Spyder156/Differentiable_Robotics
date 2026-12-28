#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until [[ -f turns.complete ]];do sleep 15;done
python -u code/atlas.py >>logs/atlas.log 2>&1
