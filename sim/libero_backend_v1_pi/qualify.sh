#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" PYTHONPATH="$PWD/code" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [[ -f /workspace/mechanism/public.ready && -f /opt/aktok_recovery_sim/LIBERO/libero/libero/benchmark/__init__.py && -x /opt/aktok_recovery_sim/venv/bin/python ]]; do sleep 3; done
/opt/aktok_recovery_sim/venv/bin/python -u code/held.py qualify --port 33211
python - <<'PY'
import json
from pathlib import Path
path=Path("native/sanity/verified.json")
data=json.loads(path.read_text())
assert data["goal"] and data["expected_goal"] and data["actual_steps"]==data["expected_steps"]
root=Path("/workspace/mechanism")
tmp=root/"native-scoring-verification.tmp"
tmp.write_bytes(path.read_bytes())
tmp.replace(root/"public.ready")
PY
