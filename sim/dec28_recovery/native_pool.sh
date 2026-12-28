#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
out=$1
method=$2
groups=$3
conditions=$4
bank=$5
shards=$6
shift 6
mkdir -p "$out"
pids=()
for ((j=0; j<shards; j++)); do
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/sim/venv/bin/python -u code/branches.py . "$out" --groups "$groups" --conditions "$conditions" --method "$method" --state-bank "$bank" --shard "$j" --shards "$shards" "$@" >"logs/${out//\//_}_$j.log" 2>&1 &
  pids+=($!)
done
bad=0
for pid in "${pids[@]}"; do wait "$pid" || bad=1; done
test "$bad" -eq 0
