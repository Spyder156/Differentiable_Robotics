#!/bin/bash
set -euo pipefail
R=/media/raghav/HardDrive1/ActionTokenisation/dec28_policy/corrective
PY=/home/raghav/miniconda3/bin/python
until test "$(find "$R/native" -name '*.npz' | wc -l)" -eq 320 && test "$(find "$R/receipts" -name '*.json' | wc -l)" -eq 320 && test "$(find "$R/diagnostics" -name '*.json' | wc -l)" -eq 18; do sleep 30; done
"$PY" encoder/dec28_policy/corrective/results.py "$R"
"$PY" encoder/dec28_policy/corrective/viewer.py
(cd "$R" && sha256sum --quiet -c evidence.sha256)
date -u '+%FT%TZ' > "$R/archive_checked.txt"
