#!/usr/bin/env bash
set -euo pipefail
dest=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/sensor_readout
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
working=/tmp/aktok_recovery_sensors_20261229
case "$1" in
  encode)
    while systemctl --user is-active --quiet sensor-readout-prep-2942.service; do sleep 3; done
    test -s "$dest/inputs.npz"
    tar -C "$dest/batches" -cf - . | "${remote[@]}" "cd $working && export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 && python -u encode.py" | tar -C "$dest/features" -xf -
    touch "$dest/encode.complete"
    ;;
  fit)
    test -f "$dest/encode.complete"
    tar -C sim/overnight_recovery_sensors -cf - fit.py | "${remote[@]}" "tar -C $working -xf -"
    tar -C "$dest" -cf - inputs.npz rows.json protocol.json features | "${remote[@]}" "cd $working && export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 && python -u fit.py" | tar -C "$dest" -xf -
    ;;
  *) exit 2;;
esac
