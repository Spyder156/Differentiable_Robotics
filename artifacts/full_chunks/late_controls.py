"""Run two final locked B comparisons only after the protected official studies exit."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import time
from expand import native
from supervise import condition


def released(folder,marker,mutex):
    if not (folder/marker).is_file() or not (folder/mutex).is_file():return False
    with (folder/mutex).open('r') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return (folder/marker).stat().st_size>0


def run(root,token,port,stop):
    tag=condition('geometry',33,'fixed10',token);stage=root/'native/worker_b';marker=stage/f'expanded-wave3_b-{tag}.complete'
    while time.time()+60<stop and not marker.exists():
        if released(root/'plan_native_long','complete','launch.mutex') and released(root/'static_cadence','shard-2.complete','shard-2.mutex'):break
        time.sleep(6)
    else:return
    cadence=root/'static_cadence';rules=json.loads((cadence/'protocol.json').read_text())
    files=[cadence/'native'/f"t{r['task']:02d}_i{r['init']:02d}_first{mode}.npz"
           for r in rules['cases'] if r['shard']==2 for mode in rules['modes']]
    if len(files)!=48 or not all(p.is_file() for p in files):raise ValueError('Missing official B cadence trajectories')
    # The single original lane progresses forward; stop if it has already reached
    # seed 33's exogenous clock, just before the last two jobs reserved here.
    if (stage/'expanded-wave3_b-geometry_s33_phase_random.log').exists():return
    print(datetime.now(timezone.utc).isoformat(),'protected B workers exited; original fixed UUID and manifest',tag,flush=True)
    native(root,tag,root/'protocol/wave3_b.jsonl','b',port,6,stop)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--token',required=True,choices=['zero','previous'])
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--port',type=int,required=True)
    p.add_argument('--stop-utc',default='2026-12-25T17:30:00+00:00');a=p.parse_args()
    run(a.root,a.token,a.port,datetime.fromisoformat(a.stop_utc).timestamp())
