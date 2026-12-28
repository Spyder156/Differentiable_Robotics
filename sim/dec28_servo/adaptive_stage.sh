#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo/adaptive
mkdir -p "$r/code"
cp sim/dec28_servo/{adaptive.py,adaptive_register.py,adaptive_fit.py,adaptive_native.py,covariance_fit.py,native.py,protocol.py,control.py,adaptive_stage.sh,adaptive_stream.sh} "$r/code/"
cp "$r"/code/{adaptive.py,adaptive_register.py,adaptive_fit.py,adaptive_native.py,covariance_fit.py} "$r/"
python - "$r" <<'PY'
import json,hashlib,datetime,sys
from pathlib import Path
r=Path(sys.argv[1]);files=['protocol.json','fit.json','covariance_protocol.json','covariance_fit.json','prefix_commands.npz','jacobian.npz','posterior.npz','adaptive.py','adaptive_fit.py','adaptive_register.py','adaptive_native.py','covariance_fit.py']
vals={f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in files};p=r/'launch.json'
if p.exists():assert json.loads(p.read_text())['files']==vals
else:p.write_text(json.dumps(dict(files=vals,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
PY
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${remote[@]}" 'mkdir -p /dev/shm/dec28_servo/adaptive'
tar -C "$r" -cf - launch.json fit.json protocol.json covariance_protocol.json covariance_fit.json prefix_commands.npz jacobian.npz posterior.npz adaptive.py adaptive_fit.py adaptive_register.py adaptive_native.py covariance_fit.py | "${remote[@]}" 'tar -C /dev/shm/dec28_servo/adaptive -xf -'
