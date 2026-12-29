#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
r="$h/encoder_ablation/recovery_replication"
w=/workspace/encoder_ablation/recovery_replication
mkdir -p "$r/code"
python - "$h" <<'PY'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1])/'encoder_ablation';out=p/'recovery_replication/model_hashes.json'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
root=p/'recovery_credit';info=dict(weights={f.stem:sha(f) for f in (root/'fits').glob('*.pt')},source_scores={f.stem:sha(f) for f in (root/'fits').glob('*.json')},fit_code=sha(Path('sim/overnight_recovery_credit/fit.py')),verified=sha(root/'verified.json'))
if out.exists():assert json.loads(out.read_text())==info
else:out.write_text(json.dumps(info,indent=2)+'\n')
PY
python sim/overnight_recovery_replication/register.py "$h"
cp sim/overnight_recovery_replication/*.{py,sh} "$r/code/"
bash artifacts/dec28/remote.sh vision "mkdir -p $w/code $w/logs $w/prefix $w/branches $w/live"
tar -C "$r" -cf - protocol.json cases.jsonl model_hashes.json inputs code | bash artifacts/dec28/remote.sh vision "cd $w && tar --no-same-owner -xf -"
bash artifacts/dec28/remote.sh vision "cd $w; test ! -e registered.json || exit 0; nohup bash code/run.sh </dev/null >logs/run.log 2>&1 &"
