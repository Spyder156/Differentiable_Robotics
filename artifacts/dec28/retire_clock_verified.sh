#!/bin/bash
set -eu
py=${PYTHON:-/home/raghav/miniconda3/bin/python}
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/dec28_clock"
folder="$h/dec28_workers/clock"
while [[ ! -f "$folder/worker_retired.json" ]];do
 if [[ -s "$r/fusion_live.complete" && -s "$r/continuous/gradient_native.complete" && -s "$r/continuous/gradients.complete" && -s "$r/options/native_0.complete" && -s "$r/options/native_1.complete" && -s "$r/metric_replication/native_0.complete" && -s "$r/metric_replication/native_1.complete" && -s "$r/metric_controls/native_0.complete" && -s "$r/metric_controls/native_1.complete" && -s "$r/act_metric/verified.json" ]];then
  if "$py" artifacts/dec28/verify_clock.py "$r" --out "$folder/local_evidence.json";then
   bash artifacts/dec28/remote.sh clock 'python /workspace/dec28/clock/code/verify_clock.py /workspace/dec28/clock' >"$folder/remote_evidence.json"
   if "$py" -c 'import json,sys;from pathlib import Path; p=Path(sys.argv[1]);assert json.loads((p/"local_evidence.json").read_text())==json.loads((p/"remote_evidence.json").read_text())' "$folder";then
    "$py" artifacts/dec28/workers.py retire clock
    exit 0
   fi
  fi
 fi
 sleep 55
done
