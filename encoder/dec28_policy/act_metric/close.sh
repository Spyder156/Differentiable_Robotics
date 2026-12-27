#!/bin/bash
set -euo pipefail
root=/workspace/dec28/clock/act_metric
until test -s "$root/native.complete" && test -s "$root/diagnostics/cross_metric.json"; do sleep 20; done
python "$root/code/results.py" "$root"
python "$root/code/viewer.py" "$root"
cd "$root"
sha256sum --quiet -c evidence.sha256
date -u '+%FT%TZ' > archive_checked.txt
