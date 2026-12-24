#!/usr/bin/env bash
set -eu
cd /workspace/aktok/grasp_branch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
run_split() {
    local split=$1 count=$2
    for ((i=0;i<count;i++)); do
        /workspace/sim/venv/bin/python -u code/generate.py --split "$split" --shard "$i" --shards "$count" >"logs/${split}_$i.log" 2>&1 &
    done
}
run_split train 5
run_split validation 2
run_split test 1
wait
