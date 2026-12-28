#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo/supervised_pose
mkdir -p "$r/code"
cp sim/dec28_servo/{adaptive.py,supervised_pose.py,pose_native.py,motion_pose.py,pose_fit.py,motion_fit.py,pose_stage.sh,pose_stream.sh,native.py,protocol.py,control.py} "$r/code/"
cp "$r"/code/{adaptive.py,supervised_pose.py,pose_native.py,motion_pose.py} "$r/"
python - "$r" <<'PY'
import json,hashlib,datetime,sys
from pathlib import Path
r=Path(sys.argv[1]);files=['protocol.json','fit.json','motion_protocol.json','motion_fit.json','prefix_commands.npz','pose.npz','motion.npz','coordinate_net.pt','adaptive.py','supervised_pose.py','pose_native.py','motion_pose.py']
v={f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in files};p=r/'launch.json'
if p.exists():assert json.loads(p.read_text())['files']==v
else:p.write_text(json.dumps(dict(files=v,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
PY
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${remote[@]}" 'mkdir -p /dev/shm/dec28_servo/supervised_pose'
tar -C "$r" -cf - launch.json protocol.json fit.json motion_protocol.json motion_fit.json prefix_commands.npz pose.npz motion.npz coordinate_net.pt adaptive.py supervised_pose.py pose_native.py motion_pose.py | "${remote[@]}" 'tar -C /dev/shm/dec28_servo/supervised_pose -xf -'
