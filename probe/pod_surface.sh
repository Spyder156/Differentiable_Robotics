#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT AKTOK_TASK=${2:-0} HF_HOME=$ROOT/hf
cd "$(dirname "$0")"
python -m pip install -q --break-system-packages "huggingface_hub>=0.34" pyarrow pandas scikit-learn matplotlib pillow "transformers>=4.50" rerun-sdk 2>&1 | tail -1
python -c "import rerun as rr; print('rerun-sdk', rr.__version__)"
python ${AKTOK_SCRIPT:-surface_probe.py}
