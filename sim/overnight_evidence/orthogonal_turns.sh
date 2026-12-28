#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [[ -f turns_null.complete ]]; do sleep 15; done
for kind in causal_all prefix_all; do
  for seed in 11 22 33; do
    python -u code/tangent_retrieval.py --representation "orthogonal_${kind}_s${seed}" >>logs/classifier_nullspace.log 2>&1
  done
done
touch turns_orthogonal.complete
