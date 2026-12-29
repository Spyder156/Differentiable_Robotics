#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/substep
remote=(bash artifacts/dec28/remote.sh vision)
w=/workspace/encoder_ablation/substep
tar -C sim/overnight_substep -cf - second_view.py view_score.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
"${remote[@]}" "cd $w && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 && /workspace/sim/venv/bin/python -u second_view.py $w >second_view_capture.log 2>&1 && python -u view_score.py $w >second_view_score.log 2>&1"
mkdir -p "$h/second_view"
rec=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics_workers/vision
read -r addr port <"$rec/address"
rsync -rlt --timeout=120 --partial-dir=.incomplete -e "ssh -o BatchMode=yes -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port" "root@$addr:$w/second_view/" "$h/second_view/"
cp sim/overnight_substep/{second_view.py,view_score.py} "$h"
"${remote[@]}" "cd $w && sha256sum second_view.py view_score.py second_view/protocol.json second_view/scores.json second_view/results_*.json second_view/*.npz" >"$h/second_view/producer.sha256"
(cd "$h" && sha256sum --quiet -c second_view/producer.sha256 && cp second_view/producer.sha256 second_view/verified.sha256)
