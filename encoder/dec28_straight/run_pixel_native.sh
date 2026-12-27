#!/usr/bin/env bash
# Transport one frozen model at a time; every native trace is verified on HDD before local spool release.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
assets=/media/raghav/HardDrive1/ActionTokenisation
run="$assets/dec28_straight/pixel_actor"
mkdir -p "$run/native" "$run/models"
node="$assets/dec28_workers/vision"
read -r vip vport < "$node/address"
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
a=(ssh -o BatchMode=yes -i "$key" -p 28201 root@213.173.110.156)
v=(ssh -o BatchMode=yes -o "UserKnownHostsFile=$node/known_hosts" -i "$key" -p "$vport" "root@$vip")
orig=/dev/shm/dec28_straight/pixel_native
vision=/workspace/aktok/dec28_straight/pixel_actor
python_bin=/home/raghav/miniconda3/bin/python
cd "$repo"
for variant in legacy initial frozen_signed train_signed frozen_stopped train_stopped frozen_direct train_direct; do
    if [[ -s "$run/native/$variant/verified.json" ]]; then continue; fi
    if [[ "$variant" == legacy ]]; then
        file="$run/legacy_ref.pt"
    else
        if [[ ! -s "$run/freeze.json" || ! -s "$run/models/$variant.pt" || ! -s "$run/models/$variant.json" ]]; then
            while ! "${v[@]}" "test -s '$vision/freeze.json'"; do sleep 35; done
            scp -q -o BatchMode=yes -o "UserKnownHostsFile=$node/known_hosts" -i "$key" -P "$vport" "root@$vip:$vision/models/$variant.pt" "$run/models/$variant.pt"
            scp -q -o BatchMode=yes -o "UserKnownHostsFile=$node/known_hosts" -i "$key" -P "$vport" "root@$vip:$vision/models/$variant.json" "$run/models/$variant.json"
            scp -q -o BatchMode=yes -o "UserKnownHostsFile=$node/known_hosts" -i "$key" -P "$vport" "root@$vip:$vision/freeze.json" "$run/freeze.json"
        fi
        file="$run/models/$variant.pt"
        "$python_bin" -c 'import json,hashlib,sys;from pathlib import Path;p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(p.with_suffix(".json").read_text())["sha256"]==json.loads((p.parent.parent/"freeze.json").read_text())[p.stem]' "$file"
    fi
    input_sha=$(sha256sum "$file" | cut -d' ' -f1)
    scp -q -o BatchMode=yes -i "$key" -P 28201 "$file" "root@213.173.110.156:$orig/active.pt.pending"
    "${a[@]}" "cd '$orig'; test \"\$(sha256sum active.pt.pending | cut -d' ' -f1)\" = '$input_sha' && mv active.pt.pending active.pt && env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH='$orig/code:/workspace/aktok/multichunk/code' python -u code/pixel_actor_native.py . '$variant' active.pt --port 17990 > logs/'$variant'.log 2>&1"
    mkdir -p "$run/native/$variant"
    rsync -rt -e "ssh -o BatchMode=yes -i $key -p 28201" "root@213.173.110.156:$orig/current_results/$variant/" "$run/native/$variant/"
    "$python_bin" "$repo/encoder/dec28_straight/verify_pixel_native.py" "$run/native/$variant" "$input_sha"
    # The remote scratch belongs to this experiment. Reclaim only files listed in the
    # locally verified packet; keep all source images, checkpoints and original datasets.
    "${a[@]}" "cd '$orig'; python code/clear_verified_spool.py 'current_results/$variant' '$input_sha'"
    echo "$variant physical recordings verified on HDD"
done

