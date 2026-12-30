#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
dir="$h/fair_motion/flow"
mkdir -p "$dir"
host=(bash sim/fair_motion_flow/host.sh)
for i in {1..100}; do
 if "${host[@]}" 'mkdir -p /workspace/fair_flow /workspace/mechanism'; then break; fi
 sleep 3
done
python3 - "$h/overnight_physics/dualview/ordered/source/design.json" "$dir/episodes.json" <<'PY'
import json,sys
from pathlib import Path
source=json.loads(Path(sys.argv[1]).read_text())["splits"]
rows=[dict(split=split,id=int(row["id"]),task=int(row["task"])) for split in ("train","validation") for row in source[split]]
assert sum(r["split"]=="train" for r in rows)==1183 and sum(r["split"]=="validation" for r in rows)==131
Path(sys.argv[2]).write_text(json.dumps(rows))
PY
tar -cf - -C sim/fair_motion_flow acquire.py -C "$dir" episodes.json | "${host[@]}" 'tar --no-same-owner -C /workspace/fair_flow -xf -'
tar -C sim/recovery_integration_mechanism -cf - public_runtime.sh | "${host[@]}" 'tar --no-same-owner -C /workspace/mechanism -xf -'
"${host[@]}" 'set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 rsync; python -m pip install -q --break-system-packages pyarrow pillow scipy requests'
"${host[@]}" 'bash /workspace/mechanism/public_runtime.sh' > "$dir/sim_setup.log" 2>&1 &
child=$!
"${host[@]}" 'cd /workspace/fair_flow && python -u acquire.py' > "$dir/acquire.log" 2>&1
wait "$child"

