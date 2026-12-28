#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
trained="$base/continuity_foundation"
medium="$base/continuity_medium"
out="$base/continuity_study"
export AKTOK_WORKER_STUDY=continuity
until [[ -s "$trained/native.complete" && -s "$medium/native.complete" ]];do sleep 20;done
python sim/continuity_foundation/report.py "$trained"
python sim/continuity_medium/study.py audit "$medium"
python sim/continuity_medium/natural_baselines.py audit "$medium" "$trained"
bash artifacts/dec28/remote.sh clock 'cd /workspace && sha256sum continuity_foundation/live/*.npz continuity_medium/live/*.npz continuity_medium/natural/*.npz' | python sim/continuity_medium/verify_remote.py "$base"
python artifacts/dec28/workers.py retire clock
python paper/continuity_reader.py --rerun
rerun rrd verify "$out/continuity.rrd"
date -u > "$out/reader.complete"
