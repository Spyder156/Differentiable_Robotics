#!/usr/bin/env bash
# Verify the whole study on the HDD before retiring this experiment's one named allocation.
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity_encoder
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/continuity_camera";worker="$h/continuity_encoder_workers/vision"
py=/home/raghav/miniconda3/bin/python
"$py" - "$worker/native_worker.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))['pod']
assert p['id']=='8mxies3iq7fu6s' and p['name']=='aktok-continuity_encoder-vision',p
PY
until bash artifacts/dec28/remote.sh vision 'cd /workspace/continuity_camera && test -s physical/complete.json && test -s use/complete.json && test -s trajectory_display.json && test -s native_training/complete.json';do sleep 15;done
bash encoder/continuity_camera/archive.sh verify
"$py" encoder/continuity_camera/verify.py "$r"
"$py" encoder/continuity_camera/native_verify.py "$r"
"$py" encoder/continuity_camera/native_report.py "$r"
"$py" encoder/continuity_camera/report.py "$r"
"$py" encoder/continuity_camera/browser.py "$r"
cp "$worker/native_worker.json" "$r/worker_created.json"
"$py" - "$r" <<'PY'
import json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1]);obj=json.loads((p/'verification.json').read_text())
assert obj['validated_models']==27 and obj['archive']['native_branch_recordings']==340
assert json.loads((p/'browser_check.json').read_text())['controls_verified']
files=['index.html','viewer_screenshot.png','heldout-command.svg','native-fork.jpg','optical-example.jpg','camera_use.json','paired_intervals.json','physical_summary.json','trajectory_display.json','browser_check.json','verification.json','archive_receipt.json','learned.sha256','worker_created.json','native_training/index.html','native_training/verification.json','native_training/summary.json','native_training/native_examples.json','native_training/browser_check.json','native_training/browser.png']
(p/'deliverables.sha256').write_text(''.join(hashlib.sha256((p/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
PY
(cd "$r"; sha256sum --quiet -c deliverables.sha256)
/usr/bin/python3 artifacts/dec28/workers.py retire vision
cp "$worker/worker_retired.json" "$r/worker_retired.json"
"$py" - "$r" "$h/runpod_ledger.log" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);id=json.loads((p/'worker_retired.json').read_text())['id'];rows=[s for s in Path(sys.argv[2]).read_text().splitlines() if id in s]
assert any('CREATE' in s for s in rows) and any('TERMINATE' in s for s in rows)
(p/'runpod_receipt.txt').write_text('\n'.join(rows)+'\n')
print('Verified artifact and confirmed retirement',id)
PY
