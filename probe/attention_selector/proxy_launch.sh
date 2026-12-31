#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/attention_motor/selector/imitation
remote=/workspace/attention_motor/selector_proxy
while [[ ! -f "$h/arrival/verified.json" ]]; do sleep 5; done
tar -C probe/attention_selector -cf - features.py protocol.py data.py secondary.py runtime.py imitation_worker.py time_basis.py | bash probe/attention_motor_host.sh "mkdir -p $remote/code $remote/arrival && tar --no-same-owner -xf - -C $remote/code"
tar -C "$h/arrival" -cf - . | bash probe/attention_motor_host.sh "tar --no-same-owner -xf - -C $remote/arrival"
bash probe/attention_motor_host.sh "cd $remote && export PYTHONPATH=$remote/code:/workspace/attention_motor OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && python -u code/imitation_worker.py --base /workspace/attention_motor --root $remote" > "$h/fit.log" 2>&1
bash probe/attention_motor_host.sh "cd $remote && tar -cf - models complete.json train_source.npz validation_source.npz" | tar --no-same-owner -xf - -C "$h"
