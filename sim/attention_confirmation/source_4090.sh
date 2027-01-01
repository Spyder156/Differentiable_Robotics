#!/usr/bin/env bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
dest="$H/attention_confirmation"
R=/dev/shm/aktok_confirm_source_january01
host=(ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${host[@]}" "mkdir -p $R/tmp; ln -sfn /workspace/aktok/encoder_v1c $R/encoder_v1c; ln -sfn /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415 $R/dino; ln -sfn /workspace/aktok/tasks.json $R/tasks.json; ln -sfn /workspace/aktok/text_clip.npz $R/text_clip.npz"
tar -cf - -C sim/attention_confirmation source_stream.py cameras.py camera_protocol.json -C ../attention_inertia network.py train.py -C ../../probe dinov2_base_config.json | "${host[@]}" "tar -xf - -C $R"
git show b4205f5:probe/attention_motor.py | "${host[@]}" "cat >$R/attention_motor.py"
"${host[@]}" "cat >$R/pilot_protocol.json" < "$H/attention_inertia/protocol.json"
tar -cf - -C "$H/care_study/motor/foundation" calibration | "${host[@]}" "cd $R; export TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1; python -u source_stream.py" | tar --no-same-owner -xf - -C "$dest"
python3 - "$dest" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]);rows={}
for p in sorted((d/'cameras').glob('*/fit/*.json')):
    meta=json.loads(p.read_text());w=p.with_suffix('.pt')
    assert meta['checkpoint_sha256']==hashlib.sha256(w.read_bytes()).hexdigest()
    rows[str(w.relative_to(d))]=meta['checkpoint_sha256']
assert len(rows)==12 and json.loads((d/'camera_fits_complete.json').read_text())['models']==12
p=d/'camera_source_4090.receipt.json';q=p.with_suffix('.part');q.write_text(json.dumps(rows,indent=2));q.replace(p)
PY
