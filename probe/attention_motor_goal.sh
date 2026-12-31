#!/usr/bin/env bash
set -euo pipefail
remote=/workspace/attention_motor
bash probe/attention_motor_host.sh "cat > $remote/text_clip.npz" < /media/raghav/HardDrive1/ActionTokenisation/dec28_policy/data/text_clip.npz
tar -C probe -cf - attention_motor.py attention_motor_fit.py attention_motor_protocol.json | bash probe/attention_motor_host.sh "tar --no-same-owner -xf - -C $remote"
bash probe/attention_motor_host.sh "cd $remote; nohup env ATTENTION_GOAL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u attention_motor_fit.py > goal_fit.log 2>&1 </dev/null &"
