#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
w="$h/overnight_physics/camera/worker";read -r ip port <"$w/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$w/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
d="root@$ip:/workspace/nightcam/semantic"
bash encoder/overnight_physics/remote.sh 'mkdir -p /workspace/nightcam/semantic/{source,prospective}'
/usr/bin/python3 - "$h/dec28_straight/sem_data/manifest.json" "$h/overnight_physics/camera" <<'PY'
import json,sys
from pathlib import Path
m=json.loads(Path(sys.argv[1]).read_text());d=Path(sys.argv[2])
for group,parts in [('source',['train','validation']),('prospective',['test'])]:
 f=sorted({Path(r['path']).name for p in parts for r in m[p]})
 (d/(group+'_semantic_files.txt')).write_text('\n'.join(f)+'\n')
PY
rsync -rt --files-from="$h/overnight_physics/camera/source_semantic_files.txt" -e "$s" "$h/grasp_branch/identity/prefixes/" "$d/source/"
rsync -rt --files-from="$h/overnight_physics/camera/prospective_semantic_files.txt" -e "$s" "$h/dec27_outcome/prospective/prefixes/" "$d/prospective/"
rsync -rt -e "$s" "$h/dec28_straight/sem_data/manifest.json" "$d/"
bash encoder/overnight_physics/remote.sh 'touch /workspace/nightcam/semantic/ready'
