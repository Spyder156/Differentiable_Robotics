#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/recovery_integration/alignment
mkdir -p "$root/train" "$root/test" "$root/logs"
for stage in train test; do
    until bash sim/recovery_integration_mechanism/remote.sh exec "test -e /workspace/mechanism/alignment/$stage.complete"; do
        bash sim/recovery_integration_mechanism/remote.sh pull "alignment/$stage/" "$root/$stage/" || true
        sleep 20
    done
    bash sim/recovery_integration_mechanism/remote.sh pull "alignment/$stage/" "$root/$stage/"
done
for f in fits.npz fit.json; do bash sim/recovery_integration_mechanism/remote.sh pull "alignment/$f" "$root/$f"; done
bash sim/recovery_integration_mechanism/remote.sh pull alignment/logs/ "$root/logs/"
python3 sim/recovery_integration_alignment/score.py "$root"
python3 sim/recovery_integration_mechanism/view.py alignment "$root" "$root/../reader/alignment"
