#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study root}
worker=(bash sim/recovery_integration_mechanism/remote.sh)
remote=/workspace/mechanism
python3 sim/recovery_integration_foundation/selective.py "$archive" register
"${worker[@]}" exec "mkdir -p $remote/foundation_source/results && ln -sfnT $remote/inputs $remote/foundation_source/reference"
"${worker[@]}" push "$archive/foundation_source/protocol.json" foundation_source/protocol.json
"${worker[@]}" push sim/recovery_integration_foundation/run.sh pi_code/run_selective.sh
"${worker[@]}" exec "cd $remote; nohup bash -c 'until test -f foundation/finished; do sleep 10; done; bash pi_code/run_selective.sh foundation_source' >foundation_source/runner.log 2>&1 </dev/null &"
mkdir -p "$archive/foundation_source/results"
until "${worker[@]}" exec "test -f $remote/foundation_source/finished"; do
    "${worker[@]}" pull 'foundation_source/results/' "$archive/foundation_source/results/" || true
    sleep 30
done
"${worker[@]}" pull 'foundation_source/' "$archive/foundation_source/"
python3 sim/recovery_integration_foundation/selective.py "$archive" seal
until test -f "$archive/analysis/native_test.json"; do sleep 10; done
if [[ -s "$archive/transfer/protocol.json" ]]; then
    # The transfer release publishes both public-policy panels after every decision lock.
    exit 0
fi
python3 sim/recovery_integration_foundation/score.py "$archive"
python3 sim/recovery_integration_foundation/selective.py "$archive" score
python3 sim/recovery_integration_mechanism/view.py foundation "$archive/foundation" "$archive/reader/foundation-recovery"
