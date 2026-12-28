#!/bin/bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_actor
P=/workspace/aktok/dec29_path_actor
A=root@213.173.110.156
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
cd "$H"
touch .acknowledged
while :; do
  for dir in code logs models; do rsync -rtq --timeout=40 -e "$SSH" "$A:$P/$dir/" "$dir/"; done
  rsync -rtq --timeout=40 -e "$SSH" "$A:$P/rows/" receipts/
  rsync -rtq --timeout=40 -e "$SSH" --include='*.npz' --exclude='*' "$A:$P/outbox/" test/
  /usr/bin/python3 - <<'PY' > .ack.next
import json,hashlib
from pathlib import Path
old=set(Path('.acknowledged').read_text().splitlines())
for r in sorted(Path('receipts').glob('*.json')):
 d=json.loads(r.read_text());name=d['file'];p=Path('test')/name
 if name in old or not p.exists():continue
 if p.stat().st_size!=d['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=d['sha256']:raise ValueError(name)
 print(name)
PY
  if test -s .ack.next; then
    $SSH "$A" "cd '$P/outbox' && xargs -r -d '\n' rm -f --" < .ack.next
    cat .ack.next >> .acknowledged
  fi
  for name in fit.complete lock.json lane0.complete lane1.complete; do
    rsync -rtq --timeout=40 --ignore-missing-args -e "$SSH" "$A:$P/$name" ./
  done
  if test "$(wc -l < .acknowledged)" -eq 504 && test -e lane0.complete && test -e lane1.complete; then break; fi
  sleep 8
done
