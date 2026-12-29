#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
w=/tmp/aktok_recovery_sensors_20261229
code=sim/overnight_recovery_sensors
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
py=/home/raghav/miniconda3/bin/python
mode=$1
case "$mode" in independent|union) ;; *) exit 2;; esac
p="$base/sensor_readout/timing_$mode"
mkdir -p "$p"
export OPENBLAS_NUM_THREADS=1
prepare_packet() {
    local part=$1 native="$base/recovery_surprise" dest="$p/package_$1"
    until "$py" -c 'from pathlib import Path;import json,sys;p=Path(sys.argv[1]);f=p/"cases.jsonl";rows=[json.loads(x) for x in f.read_text().splitlines()] if f.exists() else [];ids=[r["id"]for r in rows if r["split"]==sys.argv[2]];sys.exit(0 if ids and all((p/k/"exposed"/(i+".npz")).is_file()for k in ("early","late")for i in ids)else 1)' "$native" "$2";do sleep 3;done
    "$py" "$code/union_data.py" "$base" stage "$part"
    mkdir -p "$dest/features"
    tar -C "$dest/batches" -cf - . | "${remote[@]}" "cd $w && HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 python -u encode.py" | tar -C "$dest/features" -xf -
    if [[ "$part" == source ]];then until test -s "$native/calibration_goals.json";do sleep 3;done;fi
    "$py" "$code/union_data.py" "$base" join "$part"
}
case "$2" in
  prepare)
    cp "$code/extension_protocol.json" "$p/"
    if [[ "$mode" == independent ]];then
        ln -sf ../timing/source.npz "$p/source.npz"
        ln -sf ../timing/new.npz "$p/new.npz"
    else
        prepare_packet source cal
    fi
    tar -C "$code" -cf - extensions.py | "${remote[@]}" "tar -C $w -xf -"
    tar -h -C "$p" -cf - source.npz extension_protocol.json | "${remote[@]}" "cd $w && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python extensions.py fit $mode" | tar -C "$p" -xf -
    ;;
  predict)
    test -s "$p/weight_lock.json"
    (cd "$p" && tar -h -cf - source.npz new.npz *.pt) | "${remote[@]}" "cd $w && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python extensions.py predict $mode" > "$p/decisions.partial"
    mv "$p/decisions.partial" "$p/decisions.json"
    ;;
  test_data) prepare_packet new test;;
  *) exit 2;;
esac
