#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity
h=/media/raghav/HardDrive1/ActionTokenisation
out="$h/continuity_events";worker="$h/continuity_workers/vision"
read -r ip port < "$worker/address"
ss="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
r=(bash artifacts/dec28/remote.sh vision)
test -f "$out/copy.complete"
for fold in . familiar;do
    rsync -rt --timeout=60 -e "$ss" "root@$ip:/workspace/continuity_events/$fold/decisions/" "$out/$fold/decisions/"
    rsync -rt --timeout=60 -e "$ss" "root@$ip:/workspace/continuity_events/$fold/replay_receipt.json" "$out/$fold/"
done
"${r[@]}" 'cd /workspace/continuity_events && find decisions familiar/decisions -name "*.gz" | sort | xargs sha256sum && sha256sum fit_lock.json main_lock.json pixel_lock.json replay_receipt.json familiar/replay_receipt.json familiar/split_lock.json familiar/fit_lock.json familiar/main_lock.json main_summary.json pixel_summary.json familiar/main_summary.json causality.json' >"$out/final_checks.sha256"
(cd "$out" && sha256sum --quiet -c final_checks.sha256)
"${r[@]}" 'cd /workspace/continuity_events && sha256sum data/episodes.tar data/text_clip.npz pixels/encoder_v1c_step6000.pt pixels/task_{0..9}.npz' > "$out/source_checks.sha256"
/usr/bin/python3 - "$h" "$out" <<'PY'
import hashlib,sys,json
from pathlib import Path
h,out=map(Path,sys.argv[1:]);files={'data/episodes.tar':h/'dec28_straight/episodes.tar','data/text_clip.npz':h/'dec28_policy/data/text_clip.npz','pixels/encoder_v1c_step6000.pt':h/'dec29_workers/cache/vision/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt'}
for i in range(10):files[f'pixels/task_{i}.npz']=h/f'dec29_joint_pixels/shards/task_{i}.npz'
for line in (out/'source_checks.sha256').read_text().splitlines():
    checksum,name=line.split()
    with files[name].open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum
assert len(list((out/'models').glob('*.pt')))==39 and len(list((out/'familiar/models').glob('*.pt')))==39
F=[json.loads((out/f/'replay_receipt.json').read_text()) for f in ('.','familiar')]
assert all(v['max_normalized_arm_replay_difference']<1e-5 for v in F)
(out/'worker_archive.json').write_text(json.dumps(dict(weights=78,unseen_and_familiar_replayed=[v['episode_decisions'] for v in F],maximum_arm_errors=[v['max_normalized_arm_replay_difference'] for v in F],verified_remote_hashes=sum(len((out/n).read_text().splitlines()) for n in ('remote_evidence.sha256','final_checks.sha256')),verified_original_inputs=len(files)),indent=2))
PY
/usr/bin/python3 artifacts/dec28/workers.py retire vision
cp "$worker/worker_retired.json" "$out/worker_retired.json"
