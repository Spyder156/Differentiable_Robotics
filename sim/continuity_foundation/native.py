"""Matched long-task rollouts; native goal predicates are recorded after decisions."""
import json
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
from reader import Reader
from natural import Sim,case_name,digest,infer,seed_at
from forks import op,emit


def execute(path,case,condition,mode,sim,conn,reader):
    if path.is_file():return
    obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
    finger=sim.fingerprint();initial=digest(obs)
    reference=op(sim,'target_origin') if condition=='shift' else None
    ims=deque(maxlen=8);qs=deque(maxlen=8);past=deque(maxlen=7)
    q=[];rgb=[];wrist=[];ticks=[];decisions=[];scores=[];turns=[];dec_at=[]
    commands=[];queries=[];plans=[];pulse=None;pending=False;choice=6
    for t in range(obs['max_steps']):
        phase=t%12
        if phase==0 and reference is not None and pulse is None and t>=12:
            probe=op(sim,'approach_probe',z=reference)
            pending=(probe['xy']<.14 and -.01<probe['gap']<.20 and abs(probe['height'])<.02) or t>=60
        if phase==2 and pending:
            change=op(sim,'move_subject',amount=.065,seed=seed_at(case,0,'live-shift'))
            change.pop('intervention');obs.update(change);pulse=t;pending=False
        ims.append(obs['img'][::2,::2].copy());qs.append(obs['state'].copy())
        if phase==2 and mode not in ('fixed6','geo'):
            score,choice,bend=reader.score(ims,qs,past,plans[-1],obs['task'],mode)
            scores.append(score);turns.append(bend);decisions.append(choice);dec_at.append(t)
        if phase==0 or phase==choice:
            result=infer(conn,obs,seed_at(case,len(queries),'live'))
            plans.append(result['plan']);queries.append(t);launch=t
            if phase==0 and mode in ('fixed6','geo'):
                choice=6 if mode=='fixed6' else int(np.clip(result['k'],2,10))
                decisions.append(choice);dec_at.append(t)
        if t%8==0 or t==launch or phase==2:
            ticks.append(t);rgb.append(ims[-1]);wrist.append(obs['wrist'][::2,::2].copy())
        q.append(obs['state']);u=plans[-1][t-launch].copy();commands.append(u);past.append(u)
        obs.update(sim.step(u))
        if obs['done']:break
    n=len(commands)
    ticks.append(n);rgb.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy())
    for start in range(0,n-11,12):assert sum(start<=v<start+12 for v in queries)==2
    comp=op(sim,'finished_components')
    assert len(comp['history'])==n+1
    emit(path,**case,condition=condition,mode=mode,instruction=obs['task'],initial=finger,frame=initial,
         success=bool(obs['success']),steps=n,onset=-1 if pulse is None else pulse,cuts=queries,plans=plans,action=commands,
         q=q,choices=decisions,decision_time=dec_at,score=scores,turn=turns,rgb=rgb,wrist=wrist,frames=ticks,
         clauses=json.dumps(comp['labels']),history=np.asarray(comp['history'],dtype=bool))
    print(path.stem,int(obs['success']),n,flush=True)


def run(root,socket,server):
    torch.set_num_threads(2);reader=Reader(root)
    spec=json.loads((root/'live_protocol.json').read_text());out=root/'live';out.mkdir(exist_ok=True)
    modes=list(spec['modes'])
    if 'trained_direct' in reader.definitions and 'trained_direct' not in modes:modes.append('trained_direct')
    modes.extend(m for m in reader.definitions if m.startswith('utility_'))
    sim=Sim(port=22741,server=str(server),log=str(root/'sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for case in spec['roster']:
                condition='clean' if case['suite']=='10' else 'shift'
                for mode in modes:
                    path=out/(case_name(case)+'_'+condition+'_'+mode+'.npz')
                    execute(path,case,condition,mode,sim,conn,reader)
            conn.send(None)
    finally:sim.close()


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
