#!/usr/bin/env bash
set -eu
h=${1:?research HDD root}
py=${PYTHON:-/home/raghav/miniconda3/bin/python}
until [[ -s "$h/dec28_timing_values/summary.json" && -s "$h/dec28_straight/confirm_reach/verification.json" && -s "$h/dec28_servo/switches/verified.json" && -s "$h/dec28_servo/verified.json" && -s "$h/dec28_workers/clock/worker_retired.json" ]];do
 "$py" paper/dec28_study.py "$h"
 sleep 55
done
"$py" paper/dec28_brief.py "$h"
"$py" paper/dec28_study.py "$h"
"$py" paper/dec28_bundle.py "$h"
"$py" paper/dec28_archive.py "$h"
