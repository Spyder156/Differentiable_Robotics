#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
origin="$h/overnight_physics/actor/models"
rec="$h/overnight_physics_workers/policy";read -r addr port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
dest=/workspace/overnight_joint/strong_source
bash artifacts/dec28/remote.sh policy "mkdir -p $dest"
for seed in 11 22 33;do
 tag=bidi_$seed
 until [[ -s "$origin/$tag.json" && -s "$origin/$tag.pt" ]] && python -c 'import hashlib,json,sys;from pathlib import Path;p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(p.with_suffix(".json").read_text())["weights"]' "$origin/$tag.pt" 2>/dev/null;do sleep 15;done
 until rsync -rt --partial-dir=.incomplete --timeout=60 -e "$transport" "$origin/$tag.pt" "root@$addr:$dest/";do sleep 12;done
 rsync -rt --timeout=60 -e "$transport" "$origin/$tag.json" "root@$addr:$dest/"
done
