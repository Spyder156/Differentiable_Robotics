#!/usr/bin/env bash
set -euo pipefail
cd "$1";export ACQUISITION_ROOT="$PWD/inputs" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/code:$PWD/inputs/code:/workspace/sim"
python3 - <<'PY'
from pathlib import Path
import json,hashlib,time
r=Path('.');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((r/'protocol.json').read_text())
assert d['source_code']==sha(r/'code/collect_late.py') and d['native_actor']==sha(r/'inputs/code/recovery_native.py') and d['cases']==sha(r/'cases.jsonl')
if not (r/'registered.json').exists():
 assert not list(r.glob('*/private/*.npz')) and not list(r.glob('*/prefix/*.npz'))
 (r/'registered.json').write_text(json.dumps(dict(protocol=sha(r/'protocol.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
PY
for job in cal/prefix test/prefix cal/branches test/branches;do
 s=${job%/*};stage=${job#*/};pids=()
 for i in 0 1 2 3;do /workspace/sim/venv/bin/python -u code/collect_late.py "$PWD" "$s" "$stage" "$i" 4 >"$s/logs/${stage}_$i.log" 2>&1 & pids+=($!);done
 for pid in "${pids[@]}";do wait "$pid";done
 touch "$s/$stage.complete"
done
