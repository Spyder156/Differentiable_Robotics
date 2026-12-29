#!/usr/bin/env bash
set -euo pipefail
cd "$1"
export ACQUISITION_ROOT="$PWD/inputs" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/inputs/code:/workspace/sim"
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
r=Path('.');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((r/'protocol.json').read_text())
assert sha(r/'cases.jsonl')==d['case_registry'] and sha(r/'code/native.py')==d['collector'] and sha(r/'native_actor_registry.json')==d['actors']
for k,v in json.loads((r/'native_actor_registry.json').read_text())['input_sha256'].items():assert sha(r/'inputs'/k)==v
if not (r/'registered.json').exists():
 assert not list((r/'prefix').glob('*.npz')) and not list((r/'private').glob('*.npz'))
 (r/'registered.json').write_text(json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'protocol':sha(r/'protocol.json')})+'\n')
PY
for stage in prefix branches;do
 pids=()
 for i in 0 1 2 3;do /workspace/sim/venv/bin/python -u code/native.py "$PWD" "$stage" "$i" 4 >"logs/${stage}_$i.log" 2>&1 & pids+=($!);done
 for pid in "${pids[@]}";do wait "$pid";done
 touch "$stage.complete"
done
