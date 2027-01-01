#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/intention_study
panel=${1:-object_evidence}
[[ "$panel" == object_evidence || "$panel" == mug_evidence ]]
out="$base/$panel"
mkdir -p "$out"
read -r ip port < "$base/worker/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o UserKnownHostsFile=$base/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while true; do
    if rsync -rltq --safe-links --partial --timeout=45 --exclude='*.part' -e "$transport" "root@$ip:/workspace/intention_study/$panel/" "$out/" && [[ -s "$out/scores.json" ]]; then
        break
    fi
    sleep 30
done
python3 - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); data=json.loads((root/'scores.json').read_text())
receipts=[json.loads(f.read_text()) for f in root.glob('*_*.json')]
expected=12 if root.name=='mug_evidence' else 80
assert len(receipts)==data['enrolled']==expected
seen={r['id'] for r in receipts if r['recorded']}
assert len(seen)==data['qualified'] and seen
for r in receipts:
    if r['recorded']:
        assert hashlib.sha256((root/(r['id']+'.npz')).read_bytes()).hexdigest()==r['sha256']
for record in data['models'].values():
    assert {row['case'] for row in record['rows']}==seen
    assert record['macro']['sham']['arm_mae']==0
receipt=dict(enrolled=expected,paired=len(seen),models=len(data['models']),score_sha256=hashlib.sha256((root/'scores.json').read_bytes()).hexdigest())
tmp=root/'verified.part';tmp.write_text(json.dumps(receipt,indent=2));tmp.replace(root/'verified.json')
PY
