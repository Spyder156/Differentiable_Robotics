#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
dest="$base/attention_arrival"
remote=/dev/shm/aktok_arrival_resume_20270101
host=(ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${host[@]}" "mkdir -p $remote/{code,parent,fit,tmp}"
tar -cf - -C sim/attention_arrival train.py adapter.py -C ../../probe attention_motor.py | "${host[@]}" "tar --no-same-owner -C $remote/code -xf -"
tar -cf - -C "$base/attention_motor/goal_fit" two_11.pt two_11.json source.json | "${host[@]}" "tar --no-same-owner -C $remote/parent -xf -"
python3 sim/attention_arrival/stream_source.py | "${host[@]}" "export ARRIVAL_ROOT=$remote PYTHONDONTWRITEBYTECODE=1 TMPDIR=$remote/tmp CUDA_CACHE_DISABLE=1; python -u $remote/code/train.py --stdin"
"${host[@]}" "tar -cf - -C $remote fit fit_complete.json" | tar --no-same-owner -xf - -C "$dest"
python3 - "$dest" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]);assert json.loads((d/"fit_complete.json").read_text())["models"]==6
for f in (d/"fit").glob("*.json"):assert hashlib.sha256(f.with_suffix(".pt").read_bytes()).hexdigest()==json.loads(f.read_text())["sha"]
PY
