#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
r=/workspace/intention_study
host=(bash sim/intention_study/host.sh)
until "${host[@]}" "mkdir -p $r/{code,inputs,models,features,original,logs}";do sleep 4;done
tar -C "$h/overnight_physics/dualview/ordered/inputs" -cf - tasks.json text_clip.npz design.json | "${host[@]}" "tar -C $r/inputs --no-same-owner -xf -"
tar -C "$h/fair_motion/models" -cf - fixed_11_9600.pt fixed_11_9600.json | "${host[@]}" "tar -C $r/inputs --no-same-owner -xf -"
"${host[@]}" "cat > $r/code/prior_actor.py" < sim/matched_dual_actor/model.py
"${host[@]}" "cat > $r/code/pixel_actor.py" < sim/fair_motion_models/model.py
"${host[@]}" "cat > $r/code/public_acquire.py" < sim/fair_motion_flow/acquire.py
"${host[@]}" "cat > $r/code/train_data.py" < sim/intention_study/train_data.py
"${host[@]}" "cd $r; (nohup bash -c 'set -e; python -m venv --system-site-packages /opt/intention-actor; /opt/intention-actor/bin/pip install -q pyarrow requests; /opt/intention-actor/bin/python -u code/train_data.py acquire; /opt/intention-actor/bin/python -u code/train_data.py features' >logs/data.log 2>&1 </dev/null &)"
