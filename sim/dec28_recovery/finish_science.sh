#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
until test -s complete;do sleep 6;done
python code/actor_mechanism.py .
python code/prefix_audit.py .
python code/quota_eval.py .
python code/payoff_diagnostic.py .
python code/actor_factorial.py .
python code/report.py .
python code/placement_view.py .
python code/make_view.py . v2
python code/environment_receipt.py .
python code/archive_check.py .
python - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
root=Path('.')
out={}
for prefix in ('code','source','gate_sources','gates','validation','validation_v2','validation_factorial','labels','test_states','demos','calibration','dagger'):
    for p in sorted((root/prefix).rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.part','.pyc']:
            out[str(p)]=sha256(p.read_bytes()).hexdigest()
for p in sorted(root.glob('*')):
    if p.is_file() and p.suffix in ['.json','.npz','.pt','.md','.html','.png','.pdf','.txt'] and p.name!='science_checksums.json':
        out[str(p)]=sha256(p.read_bytes()).hexdigest()
(root/'science_checksums.json').write_text(json.dumps(out,indent=2))
print(len(out),'scientific files checksummed')
PY
date -u >science.complete
