"""Adjust one optional native lane at a job boundary and measure the foundation transfer rate."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np


def write(path,value):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def running(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ')[-1].split()[0]!='Z'
    except FileNotFoundError:return False


def change(root,width):
    candidates=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if args[0].endswith(b'python') and b'evaluation_code/expand.py' in args and b'controls' in args and b'b' in args:candidates.append(int(p.name))
    if len(candidates)!=1:raise ValueError(('Expected one B optional coordinator',candidates))
    old=candidates[0]
    children=Path(f'/proc/{old}/task/{old}/children').read_text().split()
    os.kill(old,signal.SIGTERM)
    # The current rollout has its own session. It finishes before taking its
    # saved results into the new coordinator, which checks all complete rows.
    for p in children:
        while running(int(p)):time.sleep(2)
    target=root/'native/worker_b'/f'expanded-controls-{width}clients.log'
    with target.open('a') as f:
        return subprocess.Popen([sys.executable,'-u','evaluation_code/expand.py','controls','--block','b','--seeds','11','22','33',
            '--port','17282','--parallel',str(width)],cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True).pid


def measure(root,start,end):
    groups={};pool=[]
    for f in (root/'full_transfer/native').glob('t*.npz'):
        stamp=f.stat().st_mtime
        if not start<stamp<=end:continue
        with np.load(f,allow_pickle=False) as data:
            n=int(data['steps']);mode=str(data['mode']);uid=int(data['task']),int(data['init'])
        pool.append([stamp,n,mode])
        groups.setdefault(uid,{})[mode]=[stamp,n]
    # Where possible, use complete three-arm physical scenes; completed steps
    # in the entire time window additionally expose rate and boundary effects.
    matched=sorted((max(v[0] for v in ds.values()),sum(v[1] for v in ds.values())) for ds in groups.values() if set(ds)=={'geometry','free','fixed8'})
    if len(matched)<2:rate=None
    else:rate=sum(n for _,n in matched[1:])/(matched[-1][0]-matched[0][0])
    return dict(utc_start=datetime.fromtimestamp(start,timezone.utc).isoformat(),utc_end=datetime.fromtimestamp(end,timezone.utc).isoformat(),
        duration_s=end-start,completed_episodes=len(pool),steps=sum(p[1] for p in pool),gross_steps_per_second=sum(p[1] for p in pool)/(end-start),
        complete_three_arm_scenes=len(matched),triplet_boundary_steps_per_second=rate)


def oom_kills():
    vals=dict(x.split() for x in Path('/sys/fs/cgroup/memory.events').read_text().splitlines())
    return int(vals['oom_kill'])


def main(root,minutes):
    area=root/'native/worker_b';path=area/'single-lane-throughput.json'
    if path.exists():raise ValueError('Qualification already started; inspect previous evidence')
    if not (area/'full-anchor.complete').exists():raise ValueError('Original anchor still running')
    before_oom=oom_kills();new=change(root,6);start=time.time();period=minutes*60
    first=measure(root,start-period,start);entry=dict(status='measuring',six_client_pid=new,start_unix=start,before_four=first,
                                                       threshold='10% reduction in matched physical actions per second or a new OOM/error')
    print(json.dumps(first),flush=True);write(path,entry)
    while time.time()<start+period:
        if not running(new) or oom_kills()>before_oom:break
        time.sleep(10)
    end=time.time();second=measure(root,start,end)
    prev=first['triplet_boundary_steps_per_second'];after=second['triplet_boundary_steps_per_second']
    slowdown=prev is None or after is None or after<.90*prev
    risky=bool(slowdown or oom_kills()>before_oom or not running(new))
    entry.update(after_six=second,new_oom_kills=oom_kills()-before_oom,six_client_alive=running(new),material_slowdown=bool(slowdown))
    if risky and running(new):entry['restored_four_client_pid']=change(root,4)
    entry.update(status='returned_to_four' if risky else 'retain_six')
    print(json.dumps(entry),flush=True);write(path,entry)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--minutes',type=int,default=12)
    a=p.parse_args();main(a.root,a.minutes)
