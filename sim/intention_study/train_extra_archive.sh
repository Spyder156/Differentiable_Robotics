#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r ip port < "$h/worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ServerAliveInterval=12 -o UserKnownHostsFile=$h/worker/known_hosts"
while :;do
 rsync -raq --partial --exclude='*.part' --include='/sensor_factorial/***' --include='/training_examples/***' --include='/direct/***' --include='/code/***' --exclude='*' -e "$transport" root@"$ip":/workspace/intention_study/ "$h/" || true
 if [[ -s "$h/direct/selected.json" && -s "$h/sensor_factorial/complete.json" && -s "$h/training_examples/complete.json" ]];then break;fi
 sleep 10
done
python3 - "$h" <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={}
for p in (r/'direct').glob('*.pt'):
 x=sh(p);assert x==json.loads(p.with_suffix('.json').read_text())['weights'];files[str(p.relative_to(r))]=x
assert len(files)==4
s=json.loads((r/'sensor_factorial/complete.json').read_text())
assert s['scores']==sh(r/'sensor_factorial/scores.json') and s['per_episode']==sh(r/'sensor_factorial/episodes.json')
t=json.loads((r/'training_examples/complete.json').read_text())
for e in t['examples']:assert e['artifact']==sh(r/'training_examples'/f"ep{e['id']}.npz")
(r/'additional_training_verified.json').write_text(json.dumps(dict(direct=files,sensors=s,examples=t),indent=2))
PY
