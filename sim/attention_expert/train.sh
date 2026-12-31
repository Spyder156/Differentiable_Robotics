#!/usr/bin/env bash
set -euo pipefail
cd /workspace/attention_expert
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
for path in source.json encoder_v1c/encoder_v1c_step6000.pt /opt/aktok_openpi_recovery/staged;do test -s "$path" || test -e "$path";done
/opt/expert-vision/bin/python -u cache.py vision
/opt/aktok_openpi_recovery/venv/bin/python -u cache.py flow
/opt/expert-vision/bin/python -u train.py
