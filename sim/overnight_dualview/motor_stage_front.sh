#!/usr/bin/env bash
set -euo pipefail
role=$1;arm=$2;h=$3
export AKTOK_WORKER_STUDY=overnight_physics
target=(bash artifacts/dec28/remote.sh "$role")
w=/workspace/overnight_dualview
study="$h/dualview/$arm/early_proof";mkdir -p "$study"
python - "$h/encoder_ablation" "$arm" "$study" <<'PY'
import json,hashlib,sys
from pathlib import Path
root=Path(sys.argv[1]);arm=sys.argv[2];dest=Path(sys.argv[3]);shape=json.loads((root/arm/'data/design.json').read_text())['splits']
files=[r['file']for r in shape['train']+shape['validation']]
base=root/arm/'data/episodes'
assert len(files)==len(set(files))==1314
(dest/'files').write_text('\n'.join(files)+'\n')
(dest/'front_digests.json').write_text(json.dumps({file:hashlib.sha256((base/file).read_bytes()).hexdigest()for file in files},sort_keys=True))
PY
"${target[@]}" "mkdir -p $w/early/front_episodes"
tar -C "$h/encoder_ablation/$arm/data/episodes" -cf - -T "$study/files" | gzip -1 | "${target[@]}" "cd $w/early/front_episodes; gzip -dc | tar --no-same-owner -xf -"
cat "$study/front_digests.json" | "${target[@]}" "set -e; cd $w/early; cat > front_digests.part; mv front_digests.part front_digests.json; touch front.ready"
