#!/usr/bin/env bash
set -euo pipefail
cd "$1"
export ACQUISITION_ROOT="$PWD/inputs" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/code:$PWD/inputs/code:/workspace/sim"
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
r=Path('.');d=json.loads((r/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'cases.jsonl')==d['cases'] and sha(r/'native_actor_registry.json')==d['actor_registry']
a=json.loads((r/'adapter_amendment.json').read_text());assert a['prior']==d['collector'] and a['corrected']==sha(r/'code/collect_early.py') and a['records_before_fix']==0
a=json.loads((r/'native_actor_registry.json').read_text());assert sha(r/'code/early_native.py')==a['applied']
for k,v in a['inputs'].items():assert sha(r/'inputs'/k)==v
if not (r/'registered.json').exists():
 assert not list(r.glob('*/private/*.npz')) and not list(r.glob('*/prefix/*.npz'))
 (r/'registered.json').write_text(json.dumps(dict(protocol=sha(r/'protocol.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
PY
for job in cal/prefix test/prefix cal/branches test/branches;do
 split=${job%/*};stage=${job#*/};pids=()
 for i in 0 1 2 3;do /workspace/sim/venv/bin/python -u code/collect_early.py "$PWD" "$split" "$stage" "$i" 4 >"$split/logs/${stage}_$i.log" 2>&1 & pids+=($!);done
 for pid in "${pids[@]}";do wait "$pid";done
 touch "$split/$stage.complete"
done
