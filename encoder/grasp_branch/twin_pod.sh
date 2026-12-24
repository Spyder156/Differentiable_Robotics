#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/grasp_branch
root=$base/identity
cd "$base"
export HF_HOME=/workspace/aktok/hf
export PYTHONPATH="$base/policy_code:$base/code:/workspace/intent_probe"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [[ "$(find "$root/localizer_data" -name 'base_*.npz' | wc -l)" -lt 30 || "$(find "$root/training_landmarks" -name 'i*_s*.npz' | wc -l)" -lt 120 ]]; do sleep 8; done
mkdir -p "$root/models"
python -u policy_code/landmarks.py train --aux "$root/localizer_data" "$root/training_landmarks" --out "$root/models/landmarks.pt"
while ! python - "$root" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
for split,count in [('train',240),('validation',64),('test',96)]:
    p=r/f'{split}.jsonl'
    if not p.exists():sys.exit(1)
    rows=[json.loads(s) for s in p.read_text().splitlines()]
    if len(rows)!=count or not all((r/'features'/Path(e['path']).name).exists() for e in rows):sys.exit(1)
PY
do sleep 8; done
python -u policy_code/landmarks.py extract --weights "$root/models/landmarks.pt" --prefixes "$root/prefixes" --out "$root/tracks"
python -u policy_code/twin_gate.py "$root"
