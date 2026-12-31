#!/usr/bin/env bash
set -euo pipefail
remote=(bash sim/attention_confirmation/host.sh)
d=/media/raghav/HardDrive1/ActionTokenisation
r=/workspace/attention_confirmation
"${remote[@]}" "mkdir -p $r"
tar -cf - -C sim/attention_confirmation protocol.json camera_protocol.json run.py cameras.py -C ../attention_inertia network.py train.py native.py native.sh -C ../../probe dinov2_base_config.json | "${remote[@]}" "tar --no-same-owner -xf - -C $r"
git show b4205f5:probe/attention_motor.py | "${remote[@]}" "cat >$r/attention_motor.py"
tar -C "$d/dec28_straight" -cf - dino | "${remote[@]}" "tar --no-same-owner -xf - -C $r"
tar -C "$d/dec29_workers/cache/vision/workspace/aktok" -cf - tasks.json text_clip.npz encoder_v1c/encoder_v1c_step6000.pt | "${remote[@]}" "tar --no-same-owner -xf - -C $r"
tar -C "$d/attention_inertia" -cf - fit | "${remote[@]}" "tar --no-same-owner -xf - -C $r"
cat "$d/attention_inertia/protocol.json" | "${remote[@]}" "cat >$r/pilot_protocol.json"
tar -C "$d/care_study/motor/foundation" -cf - calibration | "${remote[@]}" "tar --no-same-owner -xf - -C $r"
"${remote[@]}" 'set -eu; cd /workspace/attention_confirmation; mv native.py pilot_native.py; sed -e "s@/workspace/attention_inertia@/workspace/attention_confirmation@g" -e "s/fits_complete.json/camera_fits_complete.json/" -e "s/python -u native.py/python -u run.py/" native.sh > evaluate.sh; { nohup bash -c "/opt/inertia-attention/bin/python -u cameras.py /workspace/attention_confirmation /workspace/attention_confirmation/calibration && until test -e /opt/aktok_openpi_recovery/staged && test -e /workspace/mechanism/public.ready; do sleep 5; done; bash evaluate.sh" >study.log 2>&1 </dev/null & }'
