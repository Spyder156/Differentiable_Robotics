#!/usr/bin/env bash
set -euo pipefail
cd /workspace/aktok/grasp_branch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
candidates=timing/lock/native_actions.jsonl
test -s timing/lock/freeze.json
test -s "$candidates"
mkdir -p timing/native/logs
count="${1:-4}"
pids=()
for ((i=0;i<count;i++)); do
    /workspace/sim/venv/bin/python -u code/timing.py --choices "$candidates" --out timing/native --shard "$i" --shards "$count" >"timing/native/logs/worker_$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit 1; fi
python - <<'PY'
import json
from pathlib import Path
root=Path('timing')
choices={(r['trial_id'],int(r['lift_step'])) for line in (root/'lock/native_actions.jsonl').read_text().splitlines() for r in [json.loads(line)]}
rows=[json.loads(f.read_text()) for f in sorted((root/'native/rows').glob('*.json'))]
keys={(r['trial_id'],r['lift_step']) for r in rows}
assert len(rows)==len(keys) and keys==choices
for row in rows:assert (root/'native'/row['frames_path']).exists()
temp=root/'native_outcomes.tmp'
temp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
temp.replace(root/'native_outcomes.jsonl')
print('Verified',len(rows),'outcomes')
PY
