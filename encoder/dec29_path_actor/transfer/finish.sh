#!/bin/bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
R="$H/dec29_path_actor/transfer"
W="$H/dec29_workers/policy";P=/workspace/aktok/dec29_path_actor/transfer
export PATH="/home/raghav/miniconda3/bin:/usr/local/bin:/usr/bin:/bin"
PY=/home/raghav/miniconda3/bin/python
until test -s "$R/native.complete" && test "$(find "$R/test" -name '*.npz' | wc -l)" -eq 2352 && test "$(find "$R/receipts" -name '*.json' | wc -l)" -eq 2352; do sleep 30; done
until test -s "$R/parity/report.json"; do sleep 10; done
cp -p encoder/dec29_path_actor/transfer/{results.py,viewer.py,reader.html,remote_inventory.py,finish.sh,parity.py} "$R/code/"
"$PY" encoder/dec29_path_actor/transfer/results.py "$R"
"$PY" encoder/dec29_path_actor/transfer/viewer.py "$R"
(cd "$R"; sha256sum --quiet -c evidence.sha256; unzip -tq transfer-study.zip)
read -r addr port < "$W/address"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$W/known_hosts -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p $port"
"$PY" encoder/dec29_path_actor/transfer/remote_inventory.py "$R" > "$R/local_integrity.json"
for i in 1 2 3 4; do
  if $SSH "root@$addr" "python - '$P'" < encoder/dec29_path_actor/transfer/remote_inventory.py > "$R/remote_integrity.part"; then mv "$R/remote_integrity.part" "$R/remote_integrity.json"; break; fi
  sleep 8
done
cmp "$R/local_integrity.json" "$R/remote_integrity.json"
"$PY" - "$W" <<'PY'
import json,sys
from pathlib import Path
v=json.loads((Path(sys.argv[1])/'native_worker.json').read_text())['pod']
if v['id']!='k825ph9cd0h7kr' or v['name']!='aktok-dec29-policy':raise ValueError('Unexpected worker identity')
PY
date -u '+%FT%TZ' > "$R/archive_checked.txt"
env AKTOK_WORKER_STUDY=dec29 "$PY" artifacts/dec28/workers.py retire policy
test -s "$W/worker_retired.json"
