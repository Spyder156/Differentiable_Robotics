#!/usr/bin/env bash
set -euo pipefail
r=/workspace/full_pi_pilot
mode=${1:?stock or turn};limit=${2:-8}
case "$mode" in stock|turn|fixed|direct) ;; *) exit 2;;esac
case "$limit" in 8|32|128|512|2048) ;; *) exit 2;;esac
host=(bash sim/full_pi_pilot/host.sh)
"${host[@]}" "cd $r; mkdir -p logs/actor activity; (nohup bash code/job.sh fit flock -x activity/gpu.lock env XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 XDG_CACHE_HOME=$r/cache OPENPI_DATA_HOME=$r/assets/openpi-cache PYTHONPATH=$r/code/actor:$r/release/src:$r/release/packages/openpi-client/src $r/venv/bin/python -u code/actor/train.py --mode $mode --caps $limit --save-resume > logs/actor/${mode}_${limit}.log 2>&1 </dev/null &)"
