#!/usr/bin/env bash
set -euo pipefail
cd "$1";export ACQUISITION_ROOT="$PWD/inputs" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/code:$PWD/inputs/code:/workspace/sim"
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
r=Path('.');h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((r/'protocol.json').read_text())
assert h(r/'cases.jsonl')==d['cases'] and h(r/'code/run_native.py')==d['collector'] and h(r/'inputs/code/collect.py')==d['untouched_force'] and h(r/'code/surprise_native.py')==d['new_native']
if not (r/'registered.json').exists():
 assert not list(r.glob('*/*/*.npz'));(r/'registered.json').write_text(json.dumps(dict(protocol=h(r/'protocol.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
PY
for job in cal/prefix cal/branches test/prefix test/branches;do
 s=${job%/*};stage=${job#*/};pids=()
 for i in 0 1 2 3 4 5;do /workspace/sim/venv/bin/python -u code/run_native.py "$PWD" "$s" "$stage" "$i" 6 >"$s/logs/${stage}_$i.log" 2>&1 & pids+=($!);done
 for pid in "${pids[@]}";do wait "$pid";done;touch "$s/$stage.complete"
done
