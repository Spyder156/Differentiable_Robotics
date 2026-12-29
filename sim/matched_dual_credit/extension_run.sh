#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/matched_dual/credit"
declare -ir end=$(date -u -d '2026-12-29 20:14:45 UTC' +%s)
count_branches(){ find "$r/blind_extension/branches" -name '*.npz' 2>/dev/null | wc -l; }
all_photos(){
    test -s "$r/replay/selection.json" && python - "$r/replay" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);ids=json.loads((p/'selection.json').read_text())['cases'];assert len(ids)>0
sys.exit(not all((p/(i+'_'+k+'.npz')).is_file() for i in ids for k in ('now','wait')))
PY
}
while ! test -s "$r/own/direct/primary/models/decision_lock.json"; do
    if (( $(date -u +%s)>end-180 )); then exit 2; fi
    sleep 3
done
until all_photos; do
    if (( $(date -u +%s) >= $(date -u -d '2026-12-29 20:05:15 UTC' +%s) )); then
        # The camera replay alone uses our first slot. Retain the other three for grid transfer.
        export CREDIT_SIM_PORT=27741 CREDIT_SIM_WIDTH=3
        break
    fi
    sleep 3
done
for attempt in 1 2; do
    left=$((end-$(date -u +%s)))
    if ((left<30)) || (( $(count_branches)==64 ));then break;fi
    timeout "$left" bash sim/matched_dual_credit/launch.sh extension || true
done
OPENBLAS_NUM_THREADS=1 python sim/matched_dual_credit/extension.py "$r" release
python sim/matched_dual_credit/blind_score.py "$r" --models "$h/matched_dual_actor/models" --dirname blind_extension
