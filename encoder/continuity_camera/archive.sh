#!/usr/bin/env bash
# Mirrors releasable records and weights. Original RGB/encoder inputs already have immutable HDD copies.
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
dest="$h/continuity_camera";worker="$h/continuity_encoder_workers/vision"
mkdir -p "$dest"
read -r ip port < "$worker/address"
s="ssh -o BatchMode=yes -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o ConnectTimeout=15 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
export AKTOK_WORKER_STUDY=continuity_encoder
copy(){
 for i in {1..5}; do
  if rsync -rt --partial --timeout=90 --exclude=/branch_rgb --exclude=/shards --exclude=/cache --exclude=/encoder_v1c_step6000.pt --exclude=/text_clip.npz --exclude='*.tmp' --exclude='*.part' --exclude='__pycache__' -e "$s" "root@$ip:/workspace/continuity_camera/" "$dest/";then return;fi
  sleep 3
 done
 return 1
}
if [[ "${1:-live}" == verify ]];then
 bash artifacts/dec28/remote.sh vision 'cd /workspace/continuity_camera && test -s trajectory_display.json && test -s use/complete.json && test -s physical/complete.json && test -f retention.ready && find code models evaluation physical use native_training -type f -not -name "*.tmp" -not -path "*/__pycache__/*" -print0 | sort -z | xargs -0 sha256sum > learned.sha256 && sha256sum *_fit_lock.json data_lock.json tasks.json trajectory_display.json >>learned.sha256 && sha256sum shards/*.npz >source_original.sha256 && sha256sum encoder_v1c_step6000.pt text_clip.npz >source_camera.sha256'
 copy
 (cd "$dest";sha256sum --quiet -c learned.sha256)
 /usr/bin/python3 - "$dest" "$h" <<'PY'
import hashlib,json,sys
from pathlib import Path
dest,h=map(Path,sys.argv[1:]);n=0
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for line in (dest/'source_original.sha256').read_text().splitlines():
 val,rel=line.split();p=h/'dec29_joint_pixels'/rel;assert digest(p)==val,p;n+=1
files={'encoder_v1c_step6000.pt':h/'dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt','text_clip.npz':h/'dec28_policy/data/text_clip.npz'}
for line in (dest/'source_camera.sha256').read_text().splitlines():
 val,name=line.split();assert digest(files[name])==val,name
p=dest/'physical/branch_source.json'
roster=json.loads(p.read_text())['roster']
for r in roster:
 source=Path(r['path'])
 name=source.relative_to('/workspace/continuity_camera/branch_rgb')
 assert digest(h/'dec28_straight'/name)==r['source_sha'],name
print(n,'RGB shards, camera, language and',len(roster),'native branch recordings verified')
receipt={'original_shards':n,'native_branch_recordings':len(roster),'source_inputs':{k:str(v) for k,v in files.items()},'rgb_archive':str(h/'dec29_joint_pixels/shards'),'mirrored_files':len((dest/'learned.sha256').read_text().splitlines()),'learned_manifest_sha256':digest(dest/'learned.sha256')}
(dest/'archive_receipt.json').write_text(json.dumps(receipt,indent=2))
PY
else
 copy
fi
