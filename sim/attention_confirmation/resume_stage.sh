#!/usr/bin/env bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
remote=(bash sim/attention_resume/host.sh)
R=/workspace/attention_confirmation
until "${remote[@]}" "mkdir -p $R";do sleep 4;done
tar -C sim/attention_confirmation -cf - protocol.json camera_protocol.json run.py cameras.py -C ../attention_inertia network.py train.py -C ../../probe dinov2_base_config.json | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
"${remote[@]}" "cat > $R/pilot_native.py" < sim/attention_inertia/native.py
git show b4205f5:probe/attention_motor.py | "${remote[@]}" "cat > $R/attention_motor.py"
"${remote[@]}" "cd $R; { nohup bash -c 'set -eu; python -m venv --system-site-packages /opt/confirmation-vision; /opt/confirmation-vision/bin/pip install --quiet transformers==5.27.1 scipy; /opt/confirmation-vision/bin/python -c \"import torch; from transformers import Dinov2Model; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(),torch.ones(2,device=1-1).sum().item())\"; date -u > camera_env.ready' > camera_env.log 2>&1 </dev/null & }"
tar -C "$H/care_study/motor/foundation" -cf - calibration | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
tar -C "$H/dec29_workers/cache/vision/workspace/aktok" -cf - tasks.json text_clip.npz | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
"${remote[@]}" "cat >$R/pilot_protocol.json" < "$H/attention_inertia/protocol.json"
tar -C "$H/attention_inertia" -cf - fit | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
tar -C "$H/dec28_straight" -cf - dino | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
tar -C "$H/dec29_workers/cache/vision/workspace/aktok" -cf - encoder_v1c/encoder_v1c_step6000.pt | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
until test -e "$H/attention_confirmation/camera_source_4090.receipt.json"; do sleep 4; done
tar -cf - -C "$H/attention_confirmation" cameras camera_source_4090.receipt.json camera_fits_complete.json | "${remote[@]}" "tar --no-same-owner -C $R -xf -"
"${remote[@]}" "cd $R; touch inputs.ready"
