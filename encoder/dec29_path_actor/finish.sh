#!/bin/bash
set -euo pipefail
R=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_actor
PY=/home/raghav/miniconda3/bin/python
P=/workspace/aktok/dec29_path_actor
SSH="ssh -o BatchMode=yes -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
until test -f "$R/lane0.complete" && test -f "$R/lane1.complete" && test "$(wc -l < "$R/.acknowledged")" -eq 504; do sleep 20; done
rsync -rtq -e "$SSH" "root@213.173.110.156:$P/probes.json" "$R/"
"$PY" encoder/dec29_path_actor/analysis.py "$R"
"$PY" encoder/dec29_path_actor/figure.py "$R"
"$PY" encoder/dec29_path_actor/viewer.py "$R"
(cd "$R"; sha256sum --quiet -c evidence.sha256; unzip -tq path-actor-study.zip)
date -u '+%FT%TZ' > "$R/archive_checked.txt"
