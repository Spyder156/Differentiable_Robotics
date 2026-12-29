#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
dst="$root/dualview";base="$root/encoder_ablation"
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
w=/tmp/aktok_dualview_source_20261229
"${remote[@]}" "mkdir -p $w"
tar -C sim/overnight_dualview -cf - emit_wrist.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
tar -C sim/overnight_encoder_ablation -cf - export_features.py pixel_protocol.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
tar -C "$base/inputs" -cf - grasp_state.py dinov2_base_config.json design.json sensor_pairs.npz | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
python - "$dst" "$base" <<'PY' | "${remote[@]}" "cat >$w/missing.json"
import json,sys
from pathlib import Path
root,base=map(Path,sys.argv[1:])
s=json.loads((base/"inputs/design.json").read_text())["splits"]
missing=[r["id"] for r in s["train"]+s["validation"] if not all((root/a/"source/data"/a/"episodes"/r["file"]).is_file() for a in ("ordered","static"))]
print(json.dumps(missing))
PY
tar -C "$base/weights" -cf - ordered.pt static.pt | "${remote[@]}" "cd $w && export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 && python -u emit_wrist.py" | OPENBLAS_NUM_THREADS=1 python -u sim/overnight_dualview/receive_wrist.py "$dst"
