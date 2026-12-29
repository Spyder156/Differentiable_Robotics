#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
arm="$h/overnight_physics/dualview/ordered"
until [[ -s "$arm/verified.json" ]];do sleep 30;done
python - "$arm" <<'PY'
import hashlib,json,sys
from pathlib import Path
base=Path(sys.argv[1])
rec=json.loads((base/"verified.json").read_text())
assert rec["physical_rollouts"]==480 and rec["paired_cases"]==240 and rec["source_episodes"]==1314
assert len(list((base/"outputs/ordered/native").glob("*.npz")))==480
source=json.loads((base/"source/ordered/episode_digests.json").read_text())
assert len(source)==1314
assert all(hashlib.sha256((base/"source/data/ordered/episodes"/n).read_bytes()).hexdigest()==d for n,d in source.items())
PY
python artifacts/dec28/workers.py retire dualview
test -s "$h/overnight_physics_workers/dualview/worker_retired.json"
