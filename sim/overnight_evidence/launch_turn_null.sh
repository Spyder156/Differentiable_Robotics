#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [[ -f turns.complete ]];do sleep 15;done
python -u code/train_shuffled.py >>logs/null_fit.log 2>&1
for m in initial_causal_all_s11 shuffled_causal_all_s11 shuffled_causal_all_s22 shuffled_causal_all_s33;do
 python -u code/tangent_retrieval.py --representation "$m" >>logs/null_turns.log 2>&1
done
touch turns_null.complete
