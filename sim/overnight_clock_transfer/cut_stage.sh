#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
w=/workspace/act_cut
remote=(bash artifacts/dec28/remote.sh chart)
source=(bash artifacts/dec28/remote.sh policy)
"${remote[@]}" "mkdir -p $w/{code,inputs,initial,logs,native,models}"
tar -C sim/overnight_clock_transfer -cf - cut_register.py cut_collect.py cut_fit.py cut_score.py transfer_design.py transfer_fit.py | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
tar -C sim/overnight_physics_clock -cf - mixer.py arclength.py | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
tar -C sim/overnight_attention_actor -cf - vector.py | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
if ! "${remote[@]}" "test -s $w/staged"; then
 "${source[@]}" 'cd /workspace/overnight_joint/actor && tar -cf - actor.py data.py native.py register.py' | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
 "${source[@]}" 'cd /workspace/overnight_joint/inputs && tar -cf - dinov2_base_config.json grasp_state.py native_probe.py server.py sim_client.py sim_server.py tasks.json text_clip.npz' | "${remote[@]}" "cd $w/inputs && tar --no-same-owner -xf -"
 "${source[@]}" 'cat /workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt' | "${remote[@]}" "cat > $w/inputs/camera.pt"
 "${source[@]}" 'cat /workspace/overnight_joint/strong_source/bidi_11.pt' | "${remote[@]}" "cat > $w/inputs/bidi_11.pt"
 "${source[@]}" 'cat /workspace/clock_transfer/protocol.json' | "${remote[@]}" "cat > $w/inputs/transfer_protocol.json"
 "${source[@]}" 'cd /workspace/clock_transfer/models && tar -cf - {direct,turn}_{0,1}_11.{pt,json}' | "${remote[@]}" "cd $w/initial && tar --no-same-owner -xf -"
 "${remote[@]}" "date -u >$w/staged"
fi
"${remote[@]}" "cd $w && export PYTHONPATH=$w/code:$w/inputs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BASE_SIM_SERVER=$w/inputs/sim_server.py MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 && python code/cut_register.py $w && python -u code/cut_collect.py $w >logs/native.log 2>&1 && python -u code/cut_fit.py $w >logs/fit.log 2>&1 && python code/cut_score.py $w"
