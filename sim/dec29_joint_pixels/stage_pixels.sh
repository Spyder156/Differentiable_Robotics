#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/dec29_joint_pixels
mkdir -p "$root/shards"
for t in $(seq 0 39); do
    out="$root/shards/task_$t.npz"
    if [[ -s "$out" ]]; then continue; fi
    for attempt in {1..9}; do
        if ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "OPENBLAS_NUM_THREADS=1 python - $t" <sim/dec29_joint_pixels/export.py >"$out.part" && python -m zipfile -t "$out.part" >/dev/null; then
            mv "$out.part" "$out"; break
        fi
        if [[ "$attempt" == 9 ]]; then exit 1; fi
    done
done
date -u > "$root/source.complete"
