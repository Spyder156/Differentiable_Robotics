#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
h=/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor
mkdir -p "$h/models" "$h/mature/models"
for d in . mature; do
  src="/workspace/matched_dual/$d"
  have=$(cd "$h/$d/models" && ls *.json 2>/dev/null || true)
  names=$(bash "$here/remote.sh" "cd $src/models && ls *.json 2>/dev/null" || true)
  for n in $names; do
    if printf '%s\n' "$have" | grep -Fxq "$n"; then continue; fi
    p=${n%.json}
    temp=$(mktemp -d -p "$h/$d/models")
    bash "$here/remote.sh" "cd $src/models && tar --blocking-factor=1 -cf - $n $p.pt" | tar --no-same-owner -xf - -C "$temp"
    /usr/bin/python3 - "$temp" "$p" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]);p=sys.argv[2];assert hashlib.sha256((d/(p+'.pt')).read_bytes()).hexdigest()==json.loads((d/(p+'.json')).read_text())['sha256']
PY
    mv "$temp/$p.pt" "$h/$d/models/$p.pt"
    mv "$temp/$n" "$h/$d/models/$n"
    rmdir "$temp"
  done
done
