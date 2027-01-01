#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
remote='bash sim/intention_study/host.sh'; root=/workspace/intention_study
until $remote "mkdir -p $root/{code,native/logs,native/inputs,native/models,cfg}"; do sleep 5;done
p=$(mktemp -d);trap 'rm -rf "$p"' EXIT
cp sim/intention_study/native_env.py sim/sim_client.py "$p/"
cp sim/fair_motion_models/model.py "$p/pixel_actor.py"
cp sim/matched_dual_actor/model.py "$p/prior_actor.py"
python3 sim/intention_study/native_instrument.py sim/sim_server.py "$p/sim_checked.py"
tar -C "$p" -cf - . | $remote "tar --no-same-owner -C $root/code -xf -"
tar -C "$h/dec28_policy/data" -cf - tasks.json text_clip.npz | $remote "tar --no-same-owner -C $root/native/inputs -xf -"
tar -C "$h/fair_motion/models" -cf - fixed_11_9600.pt fixed_11_9600.json | $remote "tar --no-same-owner -C $root/native/models -xf -"
$remote 'cd /workspace/intention_study; mkdir -p /workspace/sim; test -e /workspace/sim/LIBERO || ln -s /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO; lib=/opt/aktok_recovery_sim/LIBERO/libero/libero; printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\nassets: %s/assets\ndatasets: /opt/aktok_recovery_sim/LIBERO\n" "$lib" "$lib" "$lib" "$lib" >cfg/config.yaml; sha256sum code/{native_env.py,sim_client.py,sim_checked.py,pixel_actor.py,prior_actor.py} native/inputs/* native/models/* >native/bootstrap.sha256; touch native/code.ready'
