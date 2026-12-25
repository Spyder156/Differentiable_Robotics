"""Recover official task predicates only from exact replays of already sealed robot trajectories."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from sim_client import Sim


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def work(sim,path,out):
    dest=out/(path.stem+'.json')
    if dest.exists():return
    with np.load(path) as z:
        task=int(z['task']);start=int(z['init'])
        initial=sim.fresh_reset('10',task,start)
        actual=hashlib.sha256(initial['img'].tobytes()+initial['state'].tobytes()).hexdigest()
        if actual!=str(z['start_digest']):raise ValueError(f'{path.stem}: official start differs')
        obs=sim.replay_goals(z['actions'])
        flag=np.array(obs['flags'],bool)
        if (obs['q_digest']!=digest(z['q']) or obs['terminal_digest']!=digest(z['rgb'][-1])
            or obs['done']!=bool(z['success']) or len(flag)!=int(z['steps'])+1):
            raise ValueError(f'{path.stem}: action replay failed to reproduce the actual rollout')
        if bool(flag[-1].all())!=obs['done']:raise ValueError('Official goal conjunction differs from terminal success')
        new=(~flag[0]) & flag.any(0)
        acquired=[int(np.flatnonzero(flag[:,i])[0]) if new[i] else None for i in range(flag.shape[1])]
        row=dict(task=task,init=start,mode=str(z['mode']),instruction=initial['task'],goals=obs['goals'],
             initial=flag[0].tolist(),final=flag[-1].tolist(),newly_achieved=new.tolist(),
             first_newly_achieved_step=acquired,steps=int(z['steps']),native_success=bool(z['success']),
             source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native_q_digest=obs['q_digest'])
        tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(row,indent=2));tmp.replace(dest)


def run(root,server,port):
    out=root/'goals';out.mkdir(exist_ok=True)
    models=('geometry','free','fixed10','gripper')
    expected=[root/'results'/f't{task:02d}_i{start:02d}_{mode}.npz'
              for start in (19,27,35,46) for task in range(10) for mode in (('fixed10',) if start==19 else models)]
    if not all(p.exists() for p in expected):raise ValueError('The complete registered motor transfer study is required')
    sims=[]
    try:
        for i in range(2):sims.append(Sim(port=port+i,server=str(server),log=str(out/f'engine{i}.log')))
        with ThreadPoolExecutor(max_workers=2) as pool:
            def lane(job):
                i,sim=job
                for p in expected[i::2]:work(sim,p,out)
            list(pool.map(lane,enumerate(sims)))
    finally:
        for sim in sims:sim.close()
    grouped=defaultdict(list)
    for p in expected:
        row=json.loads((out/(p.stem+'.json')).read_text())
        grouped[('validation' if row['init']==19 else 'test')+'_'+row['mode']].append(row)
    summary={}
    for k,rows in grouped.items():
        summary[k]=dict(n=len(rows),any_new_during=sum(any(r['newly_achieved']) for r in rows),
            any_new_at_end=sum(any(f and not i for f,i in zip(r['final'],r['initial'])) for r in rows),
            all_at_end=sum(r['native_success'] for r in rows),
            by_task={str(i):sum(any(r['newly_achieved']) for r in rows if r['task']==i) for i in range(10)})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--server',type=Path,required=True);p.add_argument('--port',type=int,default=17540)
    a=p.parse_args();run(a.root,a.server,a.port)
