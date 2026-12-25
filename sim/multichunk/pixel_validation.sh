#!/usr/bin/env bash
set -euo pipefail
cd /workspace/aktok/multichunk
block="${1:?device block a or b}"
port="${2:-17216}"
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/sim"
for variant in frozen adapted; do
    ckpt="pixel_models/geometry_${variant}_s11.pt"
    entry=(code/rollout.py)
    if [[ "$variant" == adapted ]]; then entry=(code/pixel_rollout.py --adapt-vision "$ckpt"); fi
    python -u "${entry[@]}" --manifest "protocol/secondary/pixel_validation_$block.jsonl" \
        --kind learned --model "pixel_${variant}_s11_quota40" --weights "$ckpt" --schedule quota40 \
        --inertia --parallel 2 --port "$port" --seed 11 --frame-stride 8
done
