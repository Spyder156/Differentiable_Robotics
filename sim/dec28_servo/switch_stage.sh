#!/usr/bin/env bash
set -euo pipefail
study=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
r="$study/switches";p=/dev/shm/dec28_servo/switches
mode=${1:?};mkdir -p "$r/code" "$r/logs"
cp sim/dec28_servo/{switch_control.py,switch_native.py,switch_package.py,switch_protocol.py,switch_fit.py,switch_stream.sh,switch_stage.sh,native.py,protocol.py,control.py} "$r/code"
case "$mode" in
 source) files=(switch_native.py switch_control.py switch_fit.py switch_protocol.py protocol.json prefix_commands.npz source_lock.json);;
 policy) while ! { test -s "$r/logs/source_0.complete" && test -s "$r/logs/source_1.complete"; };do sleep 25;done
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$r/code/switch_fit.py" "$r"
  python "$r/code/switch_package.py" policy "$study" "$r/code";files=(fit.json weights.npz launch.json);;
 *) exit 2;;
esac
ssh -o BatchMode=yes -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "mkdir -p $p"
( cd "$r" && tar -cf - "${files[@]}" ) | ssh -o BatchMode=yes -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "cd $p && tar -xf -"
ssh -o BatchMode=yes -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "cd $p && sha256sum ${files[*]}" > "$r/logs/${mode}_remote.sha256"
( cd "$r" && sha256sum -c "logs/${mode}_remote.sha256" )
date -u >"$r/${mode}_staged.complete"
