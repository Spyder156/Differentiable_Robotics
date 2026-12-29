#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study root}
worker=(bash sim/recovery_integration_mechanism/remote.sh)
remote=/workspace/mechanism
until [[ -s "$archive/transfer/pi/source_features.npz" && -s "$archive/foundation_source/decision_lock.json" && -s "$archive/foundation/model.log" ]]; do sleep 8; done
"${worker[@]}" exec "cd $remote && test -f transfer/render.complete && test -f foundation_source/finished && test -f foundation/finished && test -f alignment/test.complete && test -f finished"
"${worker[@]}" push sim/recovery_integration_mechanism/provenance.py code/provenance.py
"${worker[@]}" exec "cd $remote && python code/provenance.py make $remote physical_provenance.json"
"${worker[@]}" pull physical_provenance.json "$archive/physical_provenance.json"
"${worker[@]}" pull transfer/logs/ "$archive/transfer/render_logs/"
python3 sim/recovery_integration_mechanism/provenance.py check "$archive" "$archive/physical_provenance.json"
python3 sim/recovery_integration_mechanism/worker.py retire
