#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RECOVERY_TRACK_MEMORY=1
mkdir -p destination
if ! test -s destination/table_calibration.npz; then python -c 'import numpy as np,torch; c=torch.load("adapted_locator.pt",map_location="cpu",weights_only=True); np.savez("destination/table_calibration.npz",H=c["H"][2].numpy(),z=c["z"][2].item())';fi
if ! test -s destination/reference_v2.npz;then /workspace/sim/venv/bin/python -u code/destination.py . prepare;fi
if test "$1" = dev;then /workspace/sim/venv/bin/python -u code/destination.py . development_v3 8 0 1;exit;fi
sha256sum code/destination.py destination/reference_v2.npz relative.npz adapted_locator.pt destination/states/base_states.npy >destination/deployment.lock
pids=()
for j in 0 1 2 3 4 5 6 7;do /workspace/sim/venv/bin/python -u code/destination.py . test 0,1,2,3,4,5,6,7 "$j" 8 >"logs/destination$j.log" 2>&1 & pids+=($!); done
fail=0;for p in "${pids[@]}";do wait "$p" || fail=1;done
test "$fail" -eq 0
python code/destination_report.py .
date -u >destination/complete
