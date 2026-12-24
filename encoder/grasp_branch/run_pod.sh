#!/usr/bin/env bash
set -euo pipefail
study=/workspace/aktok/grasp_branch
cd "$study"
export HF_HOME=/workspace/aktok/hf
export PYTHONPATH="$study/policy_code:$study/code:/workspace/intent_probe"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u policy_code/wait_inputs.py "$study" train 240
python -u policy_code/run_study.py --root "$study" --stage train
python -u policy_code/wait_inputs.py "$study" validation 64
python -u policy_code/run_study.py --root "$study" --stage score --splits validation
python -u policy_code/wait_inputs.py "$study" test 96
python -u policy_code/run_study.py --root "$study" --stage score --splits test
