#!/usr/bin/env bash
set -euo pipefail
# All large outputs live beneath the CLI-supplied HDD location.
out=$1
port=$2
host=$3
key=$4
until=$5
width=$6
while systemctl --user is-active --quiet aktok-fair-native-pilot; do sleep 3; done
/usr/bin/python3 - "$out/pilot" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);assert len(list(p.glob("trials/*/*.npz")))==96
PY
exec /usr/bin/python3 -u sim/fair_motion_native/transport.py --name free --study campaign --remote /tmp/aktok_fair_motion_main --out "$out" --identity "$key" --host "$host" --ssh-port "$port" --native-port 27810 --width "$width" --until "$until"
