#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [[ -f turns_null.complete ]];do sleep 8;done
python -u code/train_shuffled.py --uniform >logs/uniform_fit.log 2>&1
for seed in 11 22 33;do python -u code/tangent_retrieval.py --representation uniform_causal_all_s"$seed" >>logs/uniform_turns.log 2>&1;done
touch turns_uniform.complete
