"""Measure native placement changes when moving one boundary inside a twenty-step block."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim


def trial_list():
    suites = ('spatial', 'object', 'goal')
    sets = []
    # The base policy saw demonstration tasks in these three suites. Only gate fitting holds
    # tasks 4–9 out. The LIBERO-10 suite is also absent from base policy training.
    for split, task_ids, starts in [('train',range(4),range(10,20)), ('calibration',range(4,6),range(24,28)),
                                    ('test',range(6,10),range(36,41))]:
        for init in starts:
            for task in task_ids:
                for suite in suites:
                    sets.append(dict(split=split,suite=suite,task=task,init=init))
    for init in (36,37):
        for task in range(10):
            sets.append(dict(split='novel_suite',suite='10',task=task,init=init))
    return sets


def frame_record(obs, z, action):
    return (z.detach().float().cpu().numpy().reshape(-1),np.asarray(obs['state'],np.float32),
            np.asarray(action,np.float32))


def save(path, **arrays):
    temp=path.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


def intervention_frame(key):
    # Predetermined across all outcomes, concentrated around initial approach and acquisition.
    index=int.from_bytes(hashlib.sha256(key.encode()).digest()[:2],'big')%4
    return (20,40,60,80)[index]


def schedule(t, frame, early):
    if t == frame:
        return 5 if early else 15
    if t == frame + (5 if early else 15):
        return 15 if early else 5
    return 10


@torch.inference_mode()
def measure(assets,sims,pool,trial,out):
    key='{suite}_{task:02d}_{init:02d}'.format(**trial)
    path=out/(key+'.npz')
    if path.exists():return
    fork=intervention_frame(key)
    obs=list(pool.map(lambda s:s.reset(trial['suite'],trial['task'],trial['init']),sims))
    task_id=assets.task_id(obs[0]['task'])
    actors=[assets.state(task_id) for _ in sims]
    history=[];frames=[];last=np.zeros(7,np.float32)
    alive=[True,True];won=[False,False];steps=[0,0];calls=[0,0]
    digest=''
    for t in range(obs[0]['max_steps']):
        active=[j for j,v in enumerate(alive) if v]
        if not active:break
        shared = t<=fork
        if shared:
            if len(active)!=2 or not np.array_equal(obs[0]['img'],obs[1]['img']) or not np.array_equal(obs[0]['state'],obs[1]['state']):
                raise RuntimeError('Unequal causal observations in '+key+' at '+str(t))
            features=assets.vision_batch([obs[0]['img']])
        else:
            features=[assets.vision_batch([obs[j]['img']])[0] for j in active]
        actions=[];zs=[]
        for k,j in enumerate(active):
            z=actors[j].observe(features[0 if shared else k])
            if t==fork and j==0:
                digests=list(pool.map(lambda s:s.fingerprint(),sims))
                if digests[0]!=digests[1]:raise RuntimeError('Divergent native states for '+key)
                digest=digests[0]
            a,info=actors[j].command(schedule_length=schedule(t,fork,j==0))
            actions.append(np.asarray(assets.native_action(a)).copy())
            calls[j]+=int(info['start'])
            zs.append(z)
        if shared:
            if not np.allclose(actions[0],actions[1],rtol=0,atol=2e-6):
                raise RuntimeError('Actions diverge before scheduled switch in '+key)
            actions[1]=actions[0].copy()
            history.append(frame_record(obs[0],zs[0],last))
            history=history[-16:]
            last=actions[0]
            if t in (fork-10,fork-5,fork):frames.append(obs[0]['img'][::2,::2].copy())
        replies=list(pool.map(lambda args:sims[args[0]].step(args[1]),zip(active,actions)))
        for j,r in zip(active,replies):
            steps[j]+=1;won[j]=bool(r['success']);alive[j]=not r['done']
            obs[j].update(r)
    if not history:raise RuntimeError('Empty simulator history')
    z,q,a=map(np.stack,zip(*history))
    save(path,**trial,task_index=task_id,instruction=obs[0]['task'],fork=fork,digest=digest,
         reached=bool(digest),success=np.array(won),steps=np.array(steps),planner_calls=np.array(calls),
         z=z,q=q,prev_action=a,frames=np.asarray(frames),terminal=np.stack([r['img'][::2,::2] for r in obs]))
    print(key,won,steps,'verified' if digest else 'finished before fork',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--port',type=int,required=True);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    manifest=trial_list()
    if args.smoke:manifest=manifest[:1]
    assets=AnchorAssets()
    sims=[]
    try:
        for port in (args.port,args.port+1):
            sims.append(Sim(port=port,server=str(args.root/'code/sim_server.py'),log=str(args.root/'logs'/f'sim{port}.log')))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i,tr in enumerate(manifest):
                if i%args.shards==args.shard:measure(assets,sims,pool,tr,out)
    finally:
        for s in sims:s.close()


if __name__=='__main__':main()
