#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/evidence
if [[ "$1" == "guard" ]]; then
  [[ -f "$h/worker/worker_retired.json" ]] && exit 0
  # Last-resort spending bound. Preserve the continuously mirrored partial record and a timestamp before releasing only our rental.
  /usr/bin/python3 -c 'import datetime,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); (p/"budget_guard.json").write_text(json.dumps({"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"raw_mirrored":sum(1 for _ in (p/"data").rglob("*.npz")),"verified_complete":(p/"local_verification.json").is_file()}))' "$h"
  /usr/bin/python3 sim/overnight_evidence/worker.py retire
  exit 0
fi
until [[ -s "$h/remote_complete.json" ]];do sleep 28;done
# Run a final synchronization after the marker. Both manifest and every numbered payload must match before early release.
read -r ip port < "$h/worker/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
for try in 1 2 3; do
  if rsync -rt --partial --timeout=120 --exclude='*.part' --exclude='*.tmp' --exclude='__pycache__' --exclude='/sim.tar.gz' --exclude='/dino' --exclude='/scratch' --exclude='/worker' -e "$conn" "root@$ip:/workspace/evidence/" "$h/" &&
    /usr/bin/python3 sim/overnight_evidence/archive.py verify "$h"; then
    /usr/bin/python3 sim/overnight_evidence/worker.py retire
    exit 0
  fi
  sleep 20
done
exit 1
