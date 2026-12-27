#!/usr/bin/env bash
# Publish each complete, locally verified native cohort; the final pass checks the whole archive.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
root=/media/raghav/HardDrive1/ActionTokenisation/dec28_straight
py=/home/raghav/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
last=0
while true; do
    count=$(find "$root/pixel_actor/native" -mindepth 2 -maxdepth 2 -name verified.json -type f | wc -l)
    if [[ "$count" != "$last" ]]; then
        "$py" "$code/pixel_actor_results.py" "$root"
        "$py" "$code/research_note.py" "$root"
        "$py" "$code/build_viewer.py" "$root"
        last=$count
    fi
    if [[ "$count" == 8 ]]; then break; fi
    sleep 18
done
"$py" "$code/pixel_actor_results.py" "$root" --complete
"$py" "$code/verify_archive.py" "$root" --complete
"$py" "$code/verify_viewer.py" "$root"
"$py" "$code/research_note.py" "$root"
"$py" "$code/release.py" "$root" "$root/../dec27_repr/projections.npz"
rsync -rt --exclude=__pycache__/ "$code/" "$root/code/"

