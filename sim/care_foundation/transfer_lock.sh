#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/care_study/foundation/raw
python3 - "$base" <<'PY'
from pathlib import Path
import sys,hashlib,json
p=Path(sys.argv[1])
selected=json.loads((p/"selection.json").read_text())["selected"]
assert selected["model"] in ("shadow","fork")
names=["selection.json","fork.npz","shadow.npz","protocol.json","turn.pt"]
lock={"files":{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names}}
(p/"confirmation_lock.json").write_text(json.dumps(lock,indent=2))
PY
dest=/workspace/care_foundation
host=(env AKTOK_CARE_LANE=confirmation bash sim/care_foundation/host.sh)
tar -C "$base" -cf - selection.json fork.npz shadow.npz | "${host[@]}" "tar --no-same-owner -xf - -C $dest"
cat "$base/confirmation_lock.json" | "${host[@]}" "cd $dest && cat > confirmation_lock.tmp && mv confirmation_lock.tmp confirmation_lock.json"
