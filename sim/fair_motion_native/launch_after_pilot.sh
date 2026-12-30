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
# Native EGL contexts can retain substantial working memory across task reconstructions.
# Drain completed/active episodes at the published boundary, then launch fresh contexts.
# Registry, case order, model, sensor path and acknowledged result digests stay identical.
while (( $(date +%s) < until )); do
  active_width=$width
  if [[ -f "$out/worker_width" ]]; then
    read -r active_width < "$out/worker_width"
    [[ "$active_width" =~ ^[1-9][0-9]*$ ]] && (( active_width <= width ))
  fi
  now=$(date +%s)
  batch_end=$((now + 600))
  if (( batch_end > until )); then batch_end=$until; fi
  /usr/bin/python3 -u sim/fair_motion_native/transport.py --name free --study campaign --remote /tmp/aktok_fair_motion_main --out "$out" --identity "$key" --host "$host" --ssh-port "$port" --native-port 27810 --width "$active_width" --until "$batch_end"
  now=$(date +%s)
  if (( now < batch_end || batch_end == until )); then break; fi
done
