#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
r=/workspace/intention_study
host=(bash sim/intention_study/host.sh)
until [[ -s "$h/return_gate/native_complete.json" && -s "$h/return/all_weights_lock.json" ]];do sleep 30;done
until [[ $(find "$h/native/digests" -path '*/return_*/*.json' | wc -l) == 560 ]];do sleep 30;done
"${host[@]}" "cat > $r/code/return_producer.py" < sim/intention_study/return_producer.py
"${host[@]}" "cd $r && /opt/intention-actor/bin/python code/return_producer.py"
"${host[@]}" "cat $r/return.producer.json" > "$h/return.producer.part"
mv "$h/return.producer.part" "$h/return.producer.json"
mkdir -p "$h/return/producer_code"
"${host[@]}" "cd $r/code && tar -cf - return*.py model.py native_env.py pixel_actor.py prior_actor.py sim_checked.py sim_client.py" | tar --no-same-owner -xf - -C "$h/return/producer_code"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/raghav/miniconda3/bin/python sim/intention_study/return_verify.py
