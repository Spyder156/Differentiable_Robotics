#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
p=/home/raghav/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:sim/intention_study
if [[ ${1:-} == --joint ]];then
    until [[ -s "$h/return_gate/native_complete.json" ]];do sleep 25;done
else
    until [[ -s "$h/return/all_weights_lock.json" ]] && [[ $(find "$h/native/digests" -path '*/return_*/*.json' | wc -l) -eq 560 ]];do sleep 25;done
fi
"$p" sim/intention_study/report_returns.py "$@"
"$p" sim/intention_study/plot_returns.py "$@"
"$p" sim/intention_study/report_return_reader.py "$@"
"$p" sim/intention_study/report_return_check.py "$@"
