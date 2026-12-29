#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
r=/media/raghav/HardDrive1/ActionTokenisation
localdir="$r/overnight_physics/encoder_ablation/substep"
rec="$r/overnight_physics_workers/vision"
w=/workspace/encoder_ablation/substep
remote=(bash artifacts/dec28/remote.sh vision)
tar -C sim/overnight_substep -cf - scale_transfer.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
"${remote[@]}" "cd $w && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 HF_HOME=/workspace/aktok/hf && { test -s scale_transfer/scores.json || python -u scale_transfer.py $w >scale_transfer.log 2>&1; }"
read -r addr port <"$rec/address"
mkdir -p "$localdir/scale_transfer"
rsync -rlt --timeout=120 --partial-dir=.incomplete -e "ssh -o BatchMode=yes -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port" "root@$addr:$w/scale_transfer/" "$localdir/scale_transfer/"
cp sim/overnight_substep/scale_transfer.py "$localdir"
"${remote[@]}" "cd $w && sha256sum scale_transfer.py scale_transfer/*.json" >"$localdir/scale_transfer/producer.sha256"
(cd "$localdir" && sha256sum --quiet -c scale_transfer/producer.sha256 && cp scale_transfer/producer.sha256 scale_transfer/verified.sha256)
