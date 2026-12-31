#!/usr/bin/env bash
# Run after all trajectories and post-hoc repairs on this owned worker are complete.
set -euo pipefail
lane=${AKTOK_CARE_LANE:-foundation}
case "$lane" in foundation|confirmation) ;; *) exit 2 ;; esac
base=/media/raghav/HardDrive1/ActionTokenisation/care_study/$lane
if [[ "$lane" == foundation ]]; then
    required='complete.json reference_complete.json ablation_complete.json allocation/complete.json allocation/noise_complete.json allocation/reserve_calendar_complete.json allocation/test_calendar_complete.json'
else
    required='confirmation_complete.json reference_complete.json confirmation_deadline.json confirmation_clauses.json allocation/confirmation_complete.json allocation/confirmation_calendar_complete.json'
fi
bash sim/care_foundation/host.sh "cd /workspace/care_foundation && for f in $required; do test -s \"\$f\" || exit 2; done"
bash sim/care_foundation/archive.sh
bash sim/care_foundation/host.sh 'cd /workspace/care_foundation && python -' > "$base/native.sha256.part" <<'PY'
from pathlib import Path
import hashlib
files=[]
for root in ('outputs','allocation','replays','reset_mismatches'):
    p=Path(root)
    if p.exists():files.extend(f for f in p.rglob('*') if f.is_file() and not f.name.endswith('.part'))
files.extend(p for p in Path('.').glob('*.json') if p.is_file())
files.extend(p for p in Path('.').glob('*.jsonl') if p.is_file())
for p in sorted(set(files)):
    with p.open('rb') as fp:digest=hashlib.file_digest(fp,'sha256').hexdigest()
    print(digest+'  '+str(p))
PY
mv "$base/native.sha256.part" "$base/native.sha256"
(cd "$base/raw" && sha256sum --quiet --check "$base/native.sha256")
wc -l "$base/native.sha256"
