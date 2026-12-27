#!/bin/bash
set -euo pipefail
project=/home/raghav/workspace/research-vault-projects/Action-Tokenisation
hdd=/media/raghav/HardDrive1/ActionTokenisation
receipt="$hdd/dec28_workers/policy/worker_retired.json"
cd "$project"
until test -s "$hdd/dec28_policy/archive_verified.txt"; do sleep 60; done
python - "$hdd" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1])
p=r/'dec28_policy'
a=json.loads((p/'archive_receipt.json').read_text())
if hashlib.sha256((p/'evidence.sha256').read_bytes()).hexdigest()!=a['evidence_sha256']:
    raise ValueError('Evidence index digest mismatch')
required={'test':864,'disturbance':432,'follower':192,'transfer':216,'breakdown':256,'joint':384,'reward':320,'ema':96}
if a['native']!=required or a['native_training']!=432 or a['terminal_training']!=192 or a['terminal_validation']!=60:
    raise ValueError('Incomplete registered native studies')
info=json.loads((r/'dec28_workers/policy/native_worker.json').read_text())
if info['pod']['id']!='rf0ox5vc8i6azg' or info['pod']['name']!='aktok-dec28-policy':
    raise ValueError('Wrong allocated worker')
PY
while ! test -s "$receipt"; do
  python artifacts/dec28/workers.py retire policy && break
  sleep 60
done
test -s "$receipt"
