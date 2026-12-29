#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/substep
remote=(bash artifacts/dec28/remote.sh vision)
w=/workspace/encoder_ablation/substep
tar -C sim/overnight_substep -cf - render_scale.py render_score.py | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
"${remote[@]}" "cd $w && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 && /workspace/sim/venv/bin/python -u render_scale.py $w >render_scale_capture.log 2>&1 && python -u render_score.py $w >render_scale_score.log 2>&1"
mkdir -p "$h/render_scale"
rec=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics_workers/vision
read -r addr port <"$rec/address"
rsync -rlt --timeout=120 --partial-dir=.incomplete -e "ssh -o BatchMode=yes -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port" "root@$addr:$w/render_scale/" "$h/render_scale/"
cp sim/overnight_substep/{render_scale.py,render_score.py} "$h"
"${remote[@]}" "cd $w && sha256sum render_scale.py render_score.py render_scale/protocol.json render_scale/scores.json render_scale/score_*.json render_scale/*.npz" >"$h/render_scale/producer.sha256"
(cd "$h" && sha256sum --quiet -c render_scale/producer.sha256 && cp render_scale/producer.sha256 render_scale/verified.sha256)
