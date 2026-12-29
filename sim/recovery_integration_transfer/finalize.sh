#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study root}
until [[ -s "$archive/transfer/decision_lock.json" && -s "$archive/foundation_source/decision_lock.json" && -s "$archive/analysis/native_test.json" ]]; do sleep 7; done
if [[ -f "$archive/curvature/protocol.json" ]]; then
    until [[ -s "$archive/curvature/decision_lock.json" ]]; do sleep 7; done
fi
python3 sim/recovery_integration_foundation/score.py "$archive"
python3 sim/recovery_integration_foundation/selective.py "$archive" score
python3 sim/recovery_integration_transfer/score.py "$archive"
python3 sim/recovery_integration_mechanism/view.py foundation "$archive/foundation" "$archive/reader/foundation-recovery"
python3 sim/recovery_integration_transfer/view.py "$archive"
touch "$archive/transfer/reader.complete"
