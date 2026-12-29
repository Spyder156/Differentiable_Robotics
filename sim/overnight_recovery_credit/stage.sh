#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
r="$h/encoder_ablation/recovery_credit"
w=/workspace/encoder_ablation/recovery_credit
parent=/workspace/encoder_ablation/token_recall
remote=(bash artifacts/dec28/remote.sh vision)
if [[ ! -s "$r/inputs.json" ]]; then python sim/overnight_recovery_credit/prepare.py "$h";fi
cp sim/overnight_recovery_credit/protocol.json "$r/protocol.json"
"${remote[@]}" "mkdir -p $w/code"
tar -C "$r" -cf - protocol.json inputs.json rows.json sensors.npz calibration.json | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
cat sim/overnight_recovery_credit/fit.py | "${remote[@]}" "cat >$w/code/fit.py"
"${remote[@]}" "cd $w && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$parent/code USE_HUB_KERNELS=0 && nohup python -u code/fit.py $w $parent </dev/null >fit.log 2>&1 &"

