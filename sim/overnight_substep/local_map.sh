#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/substep
remote=(bash artifacts/dec28/remote.sh vision)
w=/workspace/encoder_ablation/substep
tar -C sim/overnight_substep -cf - local_map.py local_score.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
"${remote[@]}" "cd $w && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 && /workspace/sim/venv/bin/python -u local_map.py $w >local_map_capture.log 2>&1 && python -u local_score.py $w >local_map_score.log 2>&1"
mkdir -p "$h/local_map"
rec=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics_workers/vision
read -r addr port <"$rec/address"
rsync -rlt --timeout=120 --partial-dir=.incomplete -e "ssh -o BatchMode=yes -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port" "root@$addr:$w/local_map/" "$h/local_map/"
cp sim/overnight_substep/{local_map.py,local_score.py} "$h"
"${remote[@]}" "cd $w && sha256sum local_map.py local_score.py local_map/protocol.json local_map/scores.json local_map/result_*.json local_map/*.npz" >"$h/local_map/producer.sha256"
(cd "$h" && sha256sum --quiet -c local_map/producer.sha256 && cp local_map/producer.sha256 local_map/verified.sha256)
