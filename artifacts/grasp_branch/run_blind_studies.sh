#!/usr/bin/env bash
set -eu
cd /workspace/aktok/grasp_branch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if test "$1" = primary; then
    while test "$(find scores -name '*.jsonl' | wc -l)" -lt 24; do sleep 5; done
    python -u evaluation_code/run_primary.py freeze
    while ! test -f vision-target/lock.json; do sleep 3; done
    python -u evaluation_code/run_primary.py execute --shards 6 --target-lock vision-target/lock.json
    python -u evaluation_code/run_primary.py report
else
    for name in inertia_geometry_both inertia_value_both raw_geometry_both raw_value_both; do
        while ! test -f "models/$name.json"; do sleep 5; done
    done
    while test "$(find -L timing/features -maxdepth 1 -name '*.npz' 2>/dev/null |wc -l)" -lt 640; do sleep 5; done
    python -u evaluation_code/timing.py score
    if ! test -f timing/lock/freeze.json; then python -u evaluation_code/timing.py freeze; fi
    while ! test -f timing/native_outcomes.jsonl; do sleep 5; done
    python -u evaluation_code/timing.py analyze --outcomes timing/native_outcomes.jsonl
fi
