#!/usr/bin/env bash
# GPU chain: export v1b features for all episodes -> train Inertia v1c (image-only pace target) -> eval v1c -> export v1c all.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT HF_HOME=$ROOT/hf
cd "$(dirname "$0")"
echo "=== export v1b all ==="; RUN=encoder_v1b STEP=6000 python export_trained.py
echo "=== train v1c ==="; RUN=encoder_v1c MODE=full ANCHOR=ccos W_VAR=1 STILL_NORM=median PACE=pixel STEPS=6000 EVAL_EVERY=1000 python train_encoder.py
echo "=== eval v1c ==="; RUN=encoder_v1c STEP=6000 python eval_encoder.py
echo "=== export v1c all ==="; RUN=encoder_v1c STEP=6000 python export_trained.py
echo "DONE v1c chain"
