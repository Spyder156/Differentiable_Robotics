#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
r="$h/actor";w=/workspace/token_maturity
remote=(bash artifacts/dec28/remote.sh recovery)
"${remote[@]}" "mkdir -p $w/{code,models,parents,source_probe,logs,native} && ln -sfn /workspace/physical_time/inputs $w/inputs"
tar -C "$r/code" -cf - actor.py native.py data.py fit.py measure.py register.py vector.py prefixes.py revision.py | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
tar -C "$r" -cf - models/bidi_{11,22,33}.pt | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
tar -C "$r/locks" -cf - bidi_{11,22,33}.json | "${remote[@]}" "cd $w/parents && tar --no-same-owner -xf -"
tar -C "$r/revision/native" -cf - spatial_t03_i06_bidi_{revised,prefix_only}_11.npz | "${remote[@]}" "cd $w/source_probe && tar --no-same-owner -xf -"
cat "$r/inputs/source_pixels.npz" | "${remote[@]}" "cat >$w/source_probe/source_pixels.npz"
cat sim/overnight_token_maturity/maturity.py | "${remote[@]}" "cat >$w/code/maturity.py"
envline="export PYTHONPATH=$w/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER=/workspace/physical_time/inputs/sim_server.py MUJOCO_GL=egl PYOPENGL_PLATFORM=egl USE_HUB_KERNELS=0"
"${remote[@]}" "cd $w && $envline && python code/maturity.py $w --register && { nohup bash -c 'until test -s /workspace/physical_time/direct_fixed/published.json;do sleep 8;done; exec python -u code/maturity.py $w --width 6' </dev/null >logs/maturity.log 2>&1 & }"
