#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/attention_arrival/native
for part in validation fit test; do
  until [[ -s "$h/forks/$part/verified.json" ]]; do sleep 10; done
  python -u sim/attention_arrival/native_report.py "$part"
done
python -u sim/attention_arrival/native_viewer.py
python -u sim/attention_arrival/native_replication.py
