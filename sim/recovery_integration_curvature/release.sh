#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study root}
until [[ -s "$archive/curvature/option/decision_lock.json" ]]; do sleep 5; done
for arm in early_active late_active signed direct; do
    until [[ $(find "$archive/native/intent/test/$arm" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l) -eq 90 ]]; do sleep 6; done
done
python3 sim/recovery_integration_curvature/score.py "$archive" option
python3 sim/recovery_integration_curvature/view.py "$archive"
