#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [[ -f features.complete ]];do sleep 15;done
# Preserve acquisition and recovery throughput. Once the first two central weights exist, fit the independent observer in its own namespace.
until [[ -f models/prefix_all_s11.json ]];do sleep 10;done
for m in causal_all prefix_all;do
  python -u code/train.py --mode "$m" --unpaired >>logs/unpaired.log 2>&1
done
for m in raw proprio commands causal_all_s11 causal_all_s22 causal_all_s33 prefix_all_s11 prefix_all_s22 prefix_all_s33;do
 python -u code/tangent_retrieval.py --representation "$m" >>logs/turn_retrieval.log 2>&1
done
touch turns.complete
