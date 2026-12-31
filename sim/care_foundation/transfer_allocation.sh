#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/care_study/foundation/raw/allocation
python3 - "$base" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert set(json.loads((p/"selection.json").read_text()))=={"turn","state"}
names=["turn.npz","state.npz","selection.json"]
(p/"confirmation_lock.json").write_text(json.dumps({n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names},indent=2))
PY
host=(env AKTOK_CARE_LANE=confirmation bash sim/care_foundation/host.sh)
dest=/workspace/care_foundation/allocation
"${host[@]}" "mkdir -p $dest"
tar -C "$base" -cf - selection.json turn.npz state.npz | "${host[@]}" "tar --no-same-owner -xf - -C $dest"
cat "$base/confirmation_lock.json" | "${host[@]}" "cd $dest && cat > lock.tmp && mv lock.tmp confirmation_lock.json"
