#!/usr/bin/env bash
set -eu
cd /dev/shm/dec27_outcome
storage=/workspace/aktok/dec27_coverage
ident=/workspace/aktok/grasp_branch/identity
export HF_HOME=/workspace/aktok/hf USE_LANG=1 DEC_LAYERS=2 TASK_EMB=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fitcmd(){ PYTHONPATH=/workspace/aktok/multichunk/code:/workspace/encoder python -u code/coverage_fit.py . "$ident" "$storage" "$1"; }
simcmd(){ PYTHONPATH=/workspace/aktok/grasp_branch/code:/workspace/sim/LIBERO /workspace/sim/venv/bin/python code/coverage_sim.py "$storage" "$ident" "$@"; }
fitcmd train
test -s "$storage/freeze.json"
simcmd init
for j in 0 1 2 3; do simcmd "$j" test >"$storage/test$j.log" 2>&1 & done
fitcmd issue
wait
fitcmd score
date -u >"$storage/complete"
