#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/overnight_physics/encoder_ablation/recovery_replication"
w=/workspace/encoder_ablation/recovery_replication
v="$h/overnight_physics_workers/vision";read -r ip port < "$v/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o UserKnownHostsFile=$v/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until [[ -f "$r/native.complete" ]];do sleep 10;done
bash artifacts/dec28/remote.sh vision "cd $w && { find inputs code prefix branches live -type f ! -name '*.pyc' ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum; sha256sum *.json *.jsonl *.npz *.complete; }" >"$r/producer.sha256"
rsync -rt --partial-dir=.partial --timeout=90 --exclude=__pycache__ --exclude='*.part' -e "$conn" "root@$ip:$w/" "$r/"
(cd "$r" && sha256sum --quiet -c producer.sha256)
/home/raghav/miniconda3/bin/python sim/overnight_recovery_replication/score.py "$r"
/home/raghav/miniconda3/bin/python sim/overnight_recovery_replication/check_reader.py "$r"
/home/raghav/miniconda3/bin/python - "$r" <<'PY'
import json,hashlib,sys,time
from pathlib import Path
r=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
res=json.loads((r/'scores.json').read_text());tot=res['totals']
assert tot['new_native_futures']==180 and tot['new_live_trajectories']==12 and tot['prefix_replays']==90
files=['scores.json','prefix_audit.json','live_audit.json','episodes.csv','native_goals.json','reader_receipt.json','reader/qa/browser.json','recovery-replication-reader.zip','producer.sha256','choice_lock.json','protocol.json']
d=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),counts=tot,live_exact_full_traces=sum(all(v['equal'].values()) for v in res['live']),verified_producer_files=len((r/'producer.sha256').read_text().splitlines()),hashes={k:sha(r/k) for k in files})
q=r/'verified.part';q.write_text(json.dumps(d,indent=2)+'\n');q.replace(r/'verified.json');print(d,flush=True)
PY
