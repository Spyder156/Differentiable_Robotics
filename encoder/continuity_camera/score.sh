#!/usr/bin/env bash
set -euo pipefail
cd /workspace/continuity_camera
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until test -s primary_fit_lock.json; do sleep 10; done
python -u code/evaluate.py . primary --best > primary_score.log 2>&1
touch primary.ready
# Bound the optional higher-force study by the allocation end.
now=$(date -u +%s)
end=$(date -u -d '2026-12-28 13:34:00 UTC' +%s)
estimate=$(python -c 'import glob,json,math; fits=[json.load(open(p))["seconds"] for p in glob.glob("models/uniform_[0-9]*.json")+glob.glob("models/selective_[0-9]*.json")]; print(math.ceil(sum(fits)*1.45+110))')
if (( now+estimate < end )); then
  python -u code/study.py . --stress > stress.log 2>&1
  python -u code/evaluate.py . stress --best > stress_score.log 2>&1
  touch stress.ready
fi
touch all.ready
