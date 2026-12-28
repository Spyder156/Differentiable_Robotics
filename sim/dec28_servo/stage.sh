#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
r=$h/dec28_servo
src=sim/dec28_servo
up=encoder/dec28_straight
mkdir -p "$r/code"
cp "$src"/*.py "$src"/*.sh "$r/code/"
cp "$up"/{action_frame,pixel_camera,straight_model}.py "$r/code/"
cp sim/sim_client.py "$r/code/"
python "$src/build_server.py" sim/sim_server.py "$r/code/server.py"
cp "$h/dec28_straight/runtime/projections.npz" "$r/projections.npz"
cp "$h/dec28_straight/guarded/models/small_straight_11.pt" "$r/small_straight_11.pt"
python - "$r" <<'PY'
from pathlib import Path
import sys,json,hashlib,datetime
r=Path(sys.argv[1]);fs=[r/n for n in ('fit.json','protocol.json','prefix_commands.npz','raw_inverse.pt','straight_inverse.pt','forward.npz','projections.npz','small_straight_11.pt')]+[r/'code'/n for n in ('native.py','protocol.py','control.py','server.py','sim_client.py','straight_model.py','pixel_camera.py')]
v={'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fs},'original_source_camera':'DINOv2-base archived RunPod snapshot f9e44c814b77203eaa57a6bdbbd535f21ede1415; source weights and goal/outcome separation locked before native execution.'}
p=r/'launch.json'
if p.exists():assert json.loads(p.read_text())['sources']==v['sources']
else:v['created']=datetime.datetime.now(datetime.timezone.utc).isoformat();p.write_text(json.dumps(v,indent=2))
PY
rk=(ssh -o BatchMode=yes -o ConnectTimeout=12 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${rk[@]}" 'mkdir -p /dev/shm/dec28_servo'
tar -C "$r" -cf - fit.json protocol.json prefix_commands.npz raw_inverse.pt straight_inverse.pt forward.npz projections.npz small_straight_11.pt launch.json | "${rk[@]}" 'tar -C /dev/shm/dec28_servo -xf -'
tar -C "$r/code" -cf - native.py control.py protocol.py straight_model.py pixel_camera.py sim_client.py server.py | "${rk[@]}" 'tar -C /dev/shm/dec28_servo -xf -'
