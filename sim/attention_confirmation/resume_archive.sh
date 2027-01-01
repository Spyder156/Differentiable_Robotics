#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
dest="$base/attention_confirmation";worker="$base/attention_resume_20270101"
until test -s "$worker/address";do sleep 4;done
read -r ip port < "$worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$worker/known_hosts"
while :;do
    if rsync -raq --partial --safe-links --exclude='*.part' --include='/native/***' --include='/cameras/***' --include='/fit/***' --include='/*.json' --include='/*.log' --exclude='*' -e "$transport" "root@$ip:/workspace/attention_confirmation/" "$dest/" && [[ -s "$dest/complete.json" ]];then break;fi
    sleep 25
done
/home/raghav/miniconda3/bin/python sim/attention_confirmation/score.py >"$dest/summary.log"
/home/raghav/miniconda3/bin/python sim/attention_confirmation/reader.py
bash sim/attention_resume/host.sh 'cd /workspace/attention_confirmation && find native cameras fit -type f \( -name "*.npz" -o -name "*.pt" -o -name "*.json" -o -name "*.alias" \) -print0 | sort -z | xargs -0 sha256sum' >"$dest/producer.sha256"
(cd "$dest"; sha256sum --quiet -c producer.sha256)
/home/raghav/miniconda3/bin/python - <<'PY'
import hashlib,json,datetime
from pathlib import Path
base=Path('/media/raghav/HardDrive1/ActionTokenisation');p=base/'attention_confirmation';out=base/'attention_resume_20270101/confirmation.archived.json'
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
d=json.loads((p/'scores.json').read_text());counts={k:d[k]['all']['n'] for k in ('primary','cameras','seeds')}
assert counts==dict(primary=160,cameras=80,seeds=40)
q=out.with_suffix('.part');q.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=counts,physical=len(list((p/'native').glob('*.npz'))),aliases=len(list((p/'native').glob('*.alias'))),scores=h(p/'scores.json'),reader=h(p/'index.html'),replays={f.name:h(f) for f in sorted((p/'reader').glob('*.webp'))},actor_and_episode_manifest=h(p/'producer.sha256')),indent=2)+'\n');q.replace(out)
PY
