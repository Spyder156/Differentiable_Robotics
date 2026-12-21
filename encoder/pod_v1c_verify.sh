#!/usr/bin/env bash
# after the v1c chain: the ten-encoder verification (dims, probes, retrace) for v1c
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT HF_HOME=$ROOT/hf
cd "$(dirname "$0")"
while ! grep -q "DONE v1c chain" $ROOT/v1c_chain.log; do sleep 60; done
echo "=== verify v1c ==="; RUN=encoder_v1c STEP=6000 python verify_encoder.py
echo "DONE verify v1c"
