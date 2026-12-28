"""Matched fixed-ten native episodes using source-trained visual motor variants."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import time
import numpy as np
import torch
from runtime import ReprMotor
from sim_client import Sim
from native_anchor import AnchorAssets
from native_inertia import OnlineInertia

STUDY=Path('/dev/shm/dec27_repr')
OUT=Path('/dev/shm/dec27_outcome/repr_native')
MODES=['raw_pooled_128','raw_spatial_128','raw_transfer_128','inertia_transfer_128','anchor']
CASES=[(suite,task,init) for init in [3,28] for task in [0,4] for suite in ['spatial','object','goal','10']]
def digest(x):
    return sha256(x).hexdigest()

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True); weights={m:STUDY/'models'/(m+'_11.pt') for m in MODES[:-1]}
    locked=dict(cases=CASES,modes=MODES,weights={k:digest(v.read_bytes()) for k,v in weights.items()},
                runtime={k:digest((STUDY/k).read_bytes()) for k in ['runtime.py','model.py','projections.npz']},
                wrapper=digest(Path(__file__).read_bytes()))
    f=OUT/'lock.json';body=json.dumps(locked,indent=2)
    if f.exists() and f.read_text()!=body:raise ValueError('Changed native science lock')
    f.write_text(body)
    assets=AnchorAssets();encoder=OnlineInertia()
    with ExitStack() as stack:
        sims=[Sim(port=17840+i,server=str(Path(__file__).with_name('sim_server.py')),log=str(OUT/f'sim{i}.log')) for i in range(4)]
        for sim in sims:stack.callback(sim.close)
        pool=stack.enter_context(ThreadPoolExecutor(4))
        for offset in range(0,len(CASES),4):
            cases=CASES[offset:offset+4]; reference={}
            for mode in MODES:
                paths=[OUT/f'{s}_t{t:02}_i{n:02}_{mode}.npz' for s,t,n in cases]
                obs=list(pool.map(lambda it:it[0].fresh_reset(*it[1]),zip(sims,cases)))
                fp=list(pool.map(lambda sim:sim.fingerprint(),sims));episodes=[]
                for i,(v,c) in enumerate(zip(obs,cases)):
                    initial=(fp[i],digest(v['img'].tobytes()+v['state'].tobytes()))
                    if c in reference and reference[c]!=initial:raise ValueError(f'Inconsistent reset {c}')
                    reference[c]=initial;tid=assets.task_id(v['task'])
                    if mode=='anchor':motor=assets.state(tid)
                    else:
                        motor=ReprMotor(weights[mode],STUDY/'projections.npz','/workspace/aktok/text_clip.npz');motor.reset(tid)
                    episodes.append(dict(policy=motor,previous=np.zeros(7,np.float32),action=[],q=[],rgb=[],frame_times=[]))
                active=[j for j,p in enumerate(paths) if not p.exists()]
                t=0
                while active:
                    cmds=[]
                    for i in active:
                        e=episodes[i];v=obs[i];z=(encoder(v['img']) if mode.startswith('inertia') else assets.vision_batch([v['img']])[0]);p=e['policy']
                        if mode=='anchor':
                            p.observe(z);normalized,info=p.command(10);cmd=assets.native_action(normalized)
                            assert bool(info['start'])==(t%10==0)
                        else:cmd=p.step(z,v['state'],e['previous'])
                        cmd=np.asarray(cmd,np.float32)
                        if cmd.shape!=(7,) or not np.isfinite(cmd).all():raise ValueError('Invalid native command')
                        if t%12==0:e['rgb'].append(v['img'][::2,::2].copy());e['frame_times'].append(t)
                        e['q'].append(v['state'].copy());e['action'].append(cmd);e['previous']=cmd.copy();cmds.append(cmd)
                    replies=list(pool.map(lambda pair:sims[pair[0]].step(pair[1]),zip(active,cmds)));next_active=[]
                    for i,res in zip(active,replies):
                        e=episodes[i];obs[i].update(res)
                        if not res['done'] and t+1<obs[i]['max_steps']:next_active.append(i);continue
                        e['rgb'].append(res['img'][::2,::2].copy());e['frame_times'].append(t+1)
                        tmp=paths[i].with_suffix('.part')
                        with tmp.open('wb') as f:np.savez_compressed(f,action=e['action'],q=e['q'],rgb=e['rgb'],frame_times=e['frame_times'],success=bool(res['success']),steps=t+1,cuts=np.arange(0,t+1,10),fingerprint=fp[i],initial=reference[cases[i]][1])
                        tmp.replace(paths[i]);print(paths[i].name,t+1,res['success'],flush=True)
                    active=next_active;t+=1
    (OUT/'complete').write_text(str(time.time()))

if __name__=='__main__':main()
