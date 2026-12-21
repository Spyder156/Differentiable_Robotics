#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT HF_HOME=$ROOT/hf
cd "$(dirname "$0")"
python -m pip install -q --break-system-packages "huggingface_hub>=0.34" pyarrow pandas matplotlib pillow "transformers>=4.54" peft scikit-learn 2>&1 | tail -1
python prep_data.py
