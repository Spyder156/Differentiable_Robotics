#!/bin/bash
set -euo pipefail
cd /workspace/aktok/dec28_policy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until test -s data/staged; do sleep 8; done
for seed in 11 22 33; do python -u code/train_actor.py --variant dino --seed "$seed"; done
