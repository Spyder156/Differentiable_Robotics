#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
remote=(bash sim/intention_study/host.sh)
until "${remote[@]}" 'test -s /workspace/intention_study/unseen/verified.json';do sleep 10;done
"${remote[@]}" 'cd /workspace/intention_study; tar -cf - unseen/{predeclared.json,weight_lock.json,errors.npz,scores.json,verified.json} logs/{direct.log,unseen.log,sensor_factorial.log,training_examples.log}' | tar --no-same-owner -xf - -C "$h"
until test -s "$h/training_verified.json" && test -s "$h/additional_training_verified.json";do sleep 3;done
# Hash the producer's actual machine outputs and inputs used for selection. Public source RGB is reacquirable by pinned revision.
"${remote[@]}" 'cd /workspace/intention_study; find models weighting direct sensor_factorial training_examples features inputs code unseen -path unseen/original -prune -o -type f \( -name "*.pt" -o -name "*.npz" -o -name "*.json" -o -name "*.py" -o -name "*.sh" \) -print0 | sort -z | xargs -0 sha256sum' > "$h/fit_producer.sha256.part"
# Code is shared with the native investigation. Snapshot every file named in the producer manifest and verify before releasing.
"${remote[@]}" 'cd /workspace/intention_study; tar --exclude=__pycache__ -cf - code' | tar --no-same-owner -xf - -C "$h"
mv "$h/fit_producer.sha256.part" "$h/fit_producer.sha256"
(cd "$h" && sha256sum --quiet -c fit_producer.sha256)
/home/raghav/miniconda3/bin/python sim/intention_study/train_reader.py "$h"
python3 - "$h" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
r=Path(sys.argv[1]);h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((r/'training_verified.json').read_text());s=json.loads((r/'additional_training_verified.json').read_text());u=json.loads((r/'unseen/verified.json').read_text())
assert a['models']==27 and len(s['direct'])==4 and u['episodes']==379 and s['sensors']['conditions']==16 and s['sensors']['models']==6
out=dict(utc=datetime.now(timezone.utc).isoformat(),model_training_runs=11,primary_weight_snapshots=9,weighting_snapshots=18,direct_snapshots=4,
         held_familiar_episodes=131,held_familiar_instructions=28,excluded_long_episodes=379,excluded_long_instructions=10,
         checksum_manifest=h(r/'fit_producer.sha256'),verified_files=len((r/'fit_producer.sha256').read_text().splitlines()),
         pinned_weighting_comparison=h(r/'fitting_comparison.json'),held_sensor_factorial=h(r/'sensor_factorial/scores.json'),
         excluded_expert_errors=h(r/'unseen/errors.npz'),reader=h(r/'training/index.html'),reader_assets={p.name:h(p) for p in sorted((r/'training').glob('*.webp'))},
         released_worker_dependency=True)
p=r/'fit.archived.json';t=p.with_suffix('.part');t.write_text(json.dumps(out,indent=2)+'\n');t.replace(p)
PY
