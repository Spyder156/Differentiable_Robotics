"""Deploy one held option at a time with causal live feedback and exact query parity."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import CHUNKS,CONTEXT,TICKS,allowed,online_starts
from native import test
from options import OptionPolicy,specification
from straight_model import VisualEncoder
from straight_runtime import VisualStream
from train import Bank


class LiveOption:
    def __init__(self,model,stats,mode,assets,stream,instruction):
        self.m=model;self.norm=stats;self.mode=mode;self.assets=assets;self.stream=stream
        task=assets.task_id(instruction);use=assets.wordmask[task].bool()
        self.goal=model.goal(assets.words[task][use].mean(0)[None])[0]
        self.arm=model.arm;self.kind=model.arm.split('_')[0]
        self.prev=np.zeros(7,np.float32);self.reset_history()

    def reset_history(self):
        self.past=deque(maxlen=CONTEXT);self.states=deque(maxlen=3);self.p=[];self.cuts=[]

    def set_case(self,case):
        pass

    def features(self,t,view,q,prev):
        m=self.m;b=t%TICKS
        sensory=torch.cat([view,q])
        token=torch.cat([view,q,prev,self.goal])
        if b==0:
            history=list(self.past) if self.past else [token]*CONTEXT
            warm,self.h=m.mix(torch.stack(history)[None]);self.states.clear()
            self.states.extend(warm[0,-2:])
            self.survival=1.;self.remaining=CHUNKS;self.started=0
        state,self.h=m.mix(token[None,None],self.h);self.past.append(token);self.states.append(state[0,0])
        hazard=float(m.hazard(torch.stack(list(self.states))[None],self.kind)[0,-1].sigmoid())
        self.p.append(hazard);issue=(b==0)
        if not issue and self.remaining>1:
            age=b-self.started;lo,hi=allowed(self.started,self.remaining)
            if self.mode=='fixed' or self.kind=='fixed':issue=age==8
            elif age==hi:issue=True
            elif lo<=age<hi:
                self.survival*=1-hazard;issue=self.survival<=.5
        if issue:
            if b:self.remaining-=1
            self.started=b;self.survival=1.;self.cuts.append(t)
            self.active=m.option(state[0,0]);self.origin=sensory
        change=sensory-self.origin
        if self.mode=='stale' or self.arm.endswith('_open'):change=torch.zeros_like(change)
        active=torch.zeros_like(self.active) if self.mode=='zero_token' else self.active
        age=torch.tensor(b-self.started,device=q.device)
        return m.emit(active,age,change)

    @torch.no_grad()
    def action(self,t,obs):
        raw=self.assets.vision_batch([obs['img']]);x=self.stream.from_raw(raw,native=True)
        vis=self.m.view(self.m.encoder(x).flatten(-2))[0];stats=self.norm
        q=(torch.as_tensor(obs['state'],dtype=vis.dtype,device=vis.device)-stats['qm'])/stats['qs']
        before=(torch.as_tensor(self.prev,device=vis.device)-stats['am'])/stats['as']
        command=(self.features(t,vis,q,before)*stats['as']+stats['am']).cpu().numpy()
        command[:6]=np.clip(command[:6],-1.,1.);command[6]=1. if command[6]>0 else -1.
        self.prev=command;return command


@torch.no_grad()
def parity(net,stats,base,assets,source,language):
    # All checks use an expert tape to make the batch and streaming observations identical.
    rows=json.loads((base/'design.json').read_text())['splits']['validation'][:4];bank=Bank(base,rows)
    sel=np.arange(len(rows));x,q,p,words,_=bank.read(sel,np.zeros(len(sel),int),stats,language)
    kind=net.arm.split('_')[0];live=net.arm.endswith('_live')
    motor,g,z=net.sequence(x,q,p,words,kind,live)
    view=net.view(net.encoder(x).flatten(-2));goals=net.goal(words)
    worst=0.;tests=0
    for i in sel:
        for mode in ('learned','fixed'):
            r=LiveOption.__new__(LiveOption);r.m=net;r.arm=net.arm;r.kind=kind;r.mode=mode;r.goal=goals[i];r.reset_history()
            r.past.extend(torch.cat([view[i,j],q[i,j],p[i,j],goals[i]]) for j in range(CONTEXT))
            stops=online_starts(g[i].sigmoid().cpu().numpy(),'fixed' if mode=='fixed' else kind)
            for t in range(TICKS):
                j=t+CONTEXT;pred=r.features(t,view[i,j],q[i,j],p[i,j])
                start=max(s for s in stops if s<=t)
                worst=max(worst,float((pred-motor[i,start,t-start]).abs().max()))
            if r.cuts!=stops:raise ValueError(('Batch/stream cut disagreement',net.arm,i,mode,r.cuts,stops, 'stream',np.round(r.p,5).tolist(),'batch',np.round(g[i].sigmoid().cpu().numpy(),5).tolist(),'command',worst))
            tests+=1
    if worst>.002:raise ValueError(('Batch/stream command mismatch',worst))
    return dict(windows=tests,commands=tests*TICKS,max_standardized_command_difference=worst,identical_cut_ticks=True)


def run(root,base,server,shard):
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    from native_anchor import AnchorAssets
    from sim_client import Sim
    spec=specification();dest=root/'native';dest.mkdir(exist_ok=True);models=root/'models'
    while not (root/'protocol.json').exists():time.sleep(5)
    if json.loads((root/'protocol.json').read_text())!=spec:raise ValueError('Changed registered protocol')
    assets=AnchorAssets();stream=VisualStream(None,base/'projections.npz')
    language=(assets.words*assets.wordmask[:,:,None].bool()).sum(1)/assets.wordmask.bool().sum(1,keepdims=True)
    sim=Sim(port=21816+shard,server=str(server),log=str(root/f'sim_{shard}.log'))
    try:
        for seed in spec['seeds']:
            for arm in ('signed_live','direct_live','fixed_live','signed_open'):
                key=f'{arm}_{seed}'
                while not (models/(key+'.json')).is_file():time.sleep(8)
                ck=torch.load(models/(key+'.pt'),map_location='cuda',weights_only=True)
                net=OptionPolicy(VisualEncoder(False),ck['lang_dim']).cuda().eval();net.arm=arm;net.load_state_dict(ck['weights'])
                receipt=parity(net,ck['stats'],base,assets,stream,language)
                (root/f'{key}_parity_{shard}.json').write_text(json.dumps(receipt,indent=1))
                for i,c in enumerate(spec['cases']):
                    if i%2!=shard:continue
                    for mode in spec['deployment'][arm]:
                        test(sim,c,dest,mode,arm,seed,net,ck['stats'],assets,stream,LiveOption)
    finally:sim.close()
    (root/f'native_{shard}.complete').write_text('done')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('server',type=Path);p.add_argument('shard',type=int)
    a=p.parse_args();torch.set_num_threads(2);run(a.root,a.base,a.server,a.shard)
