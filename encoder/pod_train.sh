#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT HF_HOME=$ROOT/hf
cd "$(dirname "$0")"
python train_encoder.py
