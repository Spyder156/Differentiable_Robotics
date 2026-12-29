#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
dest="$base/sensor_readout/third"
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
w=/tmp/aktok_recovery_sensors_20261229
code=sim/overnight_recovery_sensors
export OPENBLAS_NUM_THREADS=1
local_python=/home/raghav/miniconda3/bin/python
case "$1" in
  fit)
    "$local_python" "$code"/third_prepare.py "$base" source
    cp "$code"/third_protocol.json "$dest/"
    "${remote[@]}" "mkdir -p $w/third"
    tar -C "$code" -cf - third_model.py | "${remote[@]}" "tar -C $w -xf -"
    tar -C "$dest" -cf - source.npz third_protocol.json | "${remote[@]}" "tar -C $w/third -xf -"
    "${remote[@]}" "cd $w && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python -u third_model.py fit third"
    "${remote[@]}" "cd $w/third && tar -cf - *.pt audit.json" | tar -C "$dest" -xf -
    ;;
  encode)
    "$local_python" "$code"/third_prepare.py "$base" fresh
    mkdir -p "$dest/features"
    tar -C "$dest/batches" -cf - . | "${remote[@]}" "cd $w && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python -u encode.py" | tar -C "$dest/features" -xf -
    "$local_python" "$code"/third_prepare.py "$base" join
    ;;
  predict)
    test -f "$dest/weight_lock.json"
    tar -C "$dest" -cf - new.npz | "${remote[@]}" "tar -C $w/third -xf -"
    "${remote[@]}" "cd $w && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python third_model.py predict third third/new.npz third/decisions.json && cat third/decisions.json" > "$dest/decisions.partial"
    mv "$dest/decisions.partial" "$dest/decisions.json"
    ;;
  *) exit 2;;
esac
