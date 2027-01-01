#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
host=(bash sim/intention_study/host.sh)
until "${host[@]}" 'test -s /workspace/intention_study/features.ready.json';do sleep 4;done
mkdir -p "$h/features"
"${host[@]}" 'cd /workspace/intention_study; tar -cf - features features.ready.json' | tar --no-same-owner -C "$h" -xf -
python3 - "$h" <<'PY'
import sys,hashlib,json
from pathlib import Path
r=Path(sys.argv[1]);j=json.loads((r/'features.ready.json').read_text());files=j['files']
assert len(files)==1314
for i,s in files.items():
 with (r/'features'/f'ep{i}.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==s
p=r/'feature_archive_verified.json';p.write_text(json.dumps(dict(episodes=len(files),producer=hashlib.sha256((r/'features.ready.json').read_bytes()).hexdigest())))
PY
until test -s "$h"/weighting.complete;do sleep 4;done
/home/raghav/miniconda3/bin/python sim/intention_study/train_verify.py "$h"
