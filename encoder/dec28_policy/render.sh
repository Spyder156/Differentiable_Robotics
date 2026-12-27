#!/bin/bash
set -uo pipefail
cd /workspace/aktok/dec28_policy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while :; do
  if python -u code/audit.py "$PWD" && python -u code/report.py "$PWD"; then
    if python -u code/seal.py "$PWD"; then break; fi
  fi
  sleep 180
done
