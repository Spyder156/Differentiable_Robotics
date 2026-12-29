#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
dest="$base/sensor_readout/timing"
native="$base/recovery_timing"
working=/tmp/aktok_recovery_sensors_20261229
code=sim/overnight_recovery_sensors
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
py=/home/raghav/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1
mkdir -p "$dest/features"
case "$1" in
  fit)
    cp "$code/timing_protocol.json" "$dest/"
    until [[ -d "$native/exposed" ]] && [[ $(find "$native/exposed" -name '*.npz' -type f | wc -l) == 90 ]];do sleep 3;done
    "$py" "$code/timing_data.py" "$base" stage
    tar -C "$dest/batches" -cf - . | "${remote[@]}" "cd $working && HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 python -u encode.py" | tar -C "$dest/features" -xf -
    until test -s "$native/calibration_goals.json";do sleep 3;done
    "$py" "$code/timing_data.py" "$base" join
    "${remote[@]}" "mkdir -p $working/timing"
    tar -C "$code" -cf - timing_model.py | "${remote[@]}" "tar -C $working -xf -"
    tar -C "$dest" -cf - source.npz timing_protocol.json | "${remote[@]}" "tar -C $working/timing -xf -"
    "${remote[@]}" "cd $working && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python timing_model.py fit timing"
    "${remote[@]}" "cd $working/timing && tar -cf - *.pt audit.json" | tar -C "$dest" -xf -
    ;;
  predict)
    test -s "$dest/weight_lock.json"
    tar -C "$dest" -cf - new.npz | "${remote[@]}" "tar -C $working/timing -xf -"
    "${remote[@]}" "cd $working && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python timing_model.py predict timing && cat timing/decisions.json" > "$dest/decisions.partial"
    mv "$dest/decisions.partial" "$dest/decisions.json"
    ;;
  *) exit 2;;
esac
