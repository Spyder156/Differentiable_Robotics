#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
h=/media/raghav/HardDrive1/ActionTokenisation
study="$h/dec29_joint_deployment"
worker="$h/dec29_workers/recovery"
read -r addr port < "$worker/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
dest="root@$addr:/workspace/dec29_joint_deployment"
remote=(bash artifacts/dec28/remote.sh recovery)
"${remote[@]}" 'mkdir -p /workspace/dec29_joint_deployment/{code,records,parity,log}'
"${remote[@]}" 'DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgles2 libgl1 >/workspace/dec29_joint_deployment/log/egl-install.log 2>&1'
rsync -rt --timeout=50 -e "$s" sim/dec29_joint_deployment/{deployment,protocol,seal}.py sim/{sim_client,sim_server}.py sim/dec29_path_demo/native.py "$dest/code/"
rsync -rt --timeout=50 -e "$s" "$study/native_protocol.json" "$h/dec28_policy/data/tasks.json" "$dest/"
"${remote[@]}" 'cd /workspace/dec29_joint_deployment && (nohup env PYTHONPATH=/workspace/dec29_joint_pixels/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -u code/seal.py /workspace/dec29_joint_pixels /workspace/dec29_joint_deployment >seal.log 2>&1 </dev/null &)'
"${remote[@]}" 'cd /workspace/dec29_joint_deployment && (nohup bash -c "while ! test -f /workspace/dec28/sim_ready; do sleep 4; done; export PYTHONPATH=/workspace/dec29_joint_pixels/code HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; exec python -u code/deployment.py /workspace/dec29_joint_pixels /workspace/dec29_joint_deployment" >native.log 2>&1 </dev/null &)'
mkdir -p "$study"/{records,parity,source}
cp sim/dec29_joint_deployment/{deployment.py,protocol.py,seal.py,launch.sh} "$study/source/"
until [[ -f "$study/native.complete" ]];do
    rsync -rt --partial --timeout=60 --include=/native.complete --include=/native.log --include=/native_lock.json --include=/records --include=/records/*.npz --include=/parity --include=/parity/*.json --exclude='*' -e "$s" "$dest/" "$study/" || true
    sleep 25
done
