"""Test the learned continuous-control motor and its timing on actual LIBERO tasks."""
import argparse
from collections import deque
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from model import CHUNKS,CONTEXT,MAX,TICKS,Segmental,allowed


def registered(root):
    cases=[dict(suite=s,task=t,init=i) for i in (8,34) for s in ('object','spatial','goal','10') for t in (2,7)]
    p=root/'native_protocol.json'
    plan=dict(cases=cases,seeds=[11,22,33],arms=dict(fixed=['fixed'],direct=['direct','fixed'],signed=['signed','fixed']),
              primary='Matched eventual native task success per motor, then learned clock against same-weights fixed8. Complete blocks have four starts in 32 controls for all arms. Distinct source demonstration probe and physical evaluation.',
              state='Every run uses a fresh native scene and always observes external camera, language, end effector, and measured fingers. Each controlled axis is clipped to [-1,1]. Gripper command threshold is zero as in the common action convention.',
              prehistory='At episode start, pad four observations with the current view and zero command. At subsequent block boundaries use the four actually observed preceding feature vectors. No future frame or action available.')
    v=json.dumps(plan,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Native study registration changed')
    p.write_text(v);return plan


class Runner:
    def __init__(self,model,stats,kind,assets,project,task):
        self.m=model;self.n=stats;self.kind=kind;self.a=assets;self.proj=project
        i=assets.task_id(task);mask=assets.wordmask[i].bool();self.lang=model.goal(assets.words[i][mask].mean(0)[None])[0]
        self.past=deque(maxlen=CONTEXT);self.states=deque(maxlen=3);self.prev=np.zeros(7,np.float32)
        self.h=None;self.commands=None;self.cuts=[];self.p=[]
    def set_case(self,case):
        pass

    def voluntary(self,probability,t):
        self.survival*=1-probability
        return self.survival<=.5

    def geometry_state(self,x,y):
        return y

    def clock_score(self,states):
        return self.m.hazard(states,self.kind)

    @torch.no_grad()
    def action(self,t,obs):
        m=self.m;n=self.n;b=t%TICKS
        raw=self.a.vision_batch([obs['img']]);x=self.proj.from_raw(raw,native=True)
        vision=m.view(m.encoder(x).flatten(-2))[0]
        q=(torch.as_tensor(obs['state'],device=vision.device)-n['qm'])/n['qs']
        prev=(torch.as_tensor(self.prev,device=vision.device)-n['am'])/n['as']
        token=torch.cat([vision,q,prev,self.lang])
        if b==0:
            history=list(self.past) if self.past else [token]*CONTEXT
            _,self.h=m.mix(torch.stack(history)[None])
            self.states.clear();self.remaining=CHUNKS;self.started=0;self.survival=1.
        y,self.h=m.mix(token[None,None],self.h);self.states.append(self.geometry_state(x,y[0,0]));self.past.append(token)
        h=torch.stack(tuple(self.states))[None]
        probability=torch.sigmoid(self.clock_score(h)[0,-1]).item();self.p.append(probability)
        new=b==0
        if not new and self.remaining>1:
            age=b-self.started;lo,hi=allowed(self.started,self.remaining)
            if self.kind=='fixed':new=age==8
            elif age==hi:new=True
            elif lo<=age<hi:
                new=self.voluntary(probability,t)
        if new:
            if b!=0:self.remaining-=1
            self.started=b;self.survival=1.;self.cuts.append(t)
            self.commands=(m.motor(y[0,0]).reshape(MAX,7)*n['as']+n['am']).cpu().numpy()
        action=self.commands[b-self.started].copy()
        action[:6]=np.clip(action[:6],-1.,1.);action[6]=1. if action[6]>0 else -1.
        self.prev=action;return action


def test(sim,case,folder,mode,kind,seed,model,stats,asset,stream,runner_type=Runner):
    key="{suite}_t{task:02}_i{init:02}".format(**case)+f'_{kind}_{seed}_{mode}'
    target=folder/(key+'.json')
    if target.is_file():return
    obs=sim.fresh_reset(case['suite'],case['task'],case['init']);initial=sim.fingerprint()
    camera=sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()
    with torch.no_grad():clock=runner_type(model,stats,mode,asset,stream,obs['task'])
    clock.set_case(case)
    frames=[obs['img'][::2,::2]];timestamps=[0]
    for t in range(obs['max_steps']):
        action=clock.action(t,obs);obs.update(sim.step(action))
        if t%64==63:frames.append(obs['img'][::2,::2]);timestamps.append(t+1)
        if obs['done']:break
    steps=t+1;frames.append(obs['img'][::2,::2]);timestamps.append(steps)
    for base in range(0,steps-TICKS+1,TICKS):
        assert sum(base<=c<base+TICKS for c in clock.cuts)==CHUNKS
    out=dict(**case,kind=kind,seed=seed,mode=mode,success=bool(obs['success']),ticks=steps,cut=clock.cuts,
             probability=np.round(clock.p,4).tolist(),initial=initial,camera=camera,frames=timestamps)
    # One small contact sheet per arm for the first initialization only.
    if case['init']==8 and seed==11:
        sheet=Image.fromarray(np.concatenate(frames,axis=1));sheet.save(folder/(key+'.jpg'),quality=75)
    tmp=target.with_suffix('.part');tmp.write_text(json.dumps(out));tmp.replace(target)
    print(key,out['success'],steps,len(clock.cuts),flush=True)


def main(root,source,code,server,phase):
    root=root.resolve();spec=registered(root)
    if phase=='register':return
    sys.path.insert(0,str(code.resolve()));from straight_model import VisualEncoder
    from straight_runtime import VisualStream
    from native_anchor import AnchorAssets
    from sim_client import Sim
    folder=root/'native';folder.mkdir(exist_ok=True);asset=AnchorAssets();stream=VisualStream(None,source/'projections.npz')
    sim=Sim(port=21844,server=str(server.resolve()),log=str(root/'native_sim.log'))
    try:
        for seed in spec['seeds']:
            for kind,modes in spec['arms'].items():
                path=root/f'{kind}_{seed}.pt'
                while not (root/f'{kind}_{seed}.json').is_file():time.sleep(10)
                ck=torch.load(path,map_location='cuda',weights_only=True);model=Segmental(VisualEncoder(False),ck['lang_dim']).cuda().eval()
                model.load_state_dict(ck['weights'])
                for case in spec['cases']:
                    for mode in modes:test(sim,case,folder,mode,kind,seed,model,ck['stats'],asset,stream)
        (root/'native.complete').write_text('240 paired native runs completed\n')
    finally:sim.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ('root','source','code','server'):ap.add_argument(n,type=Path)
    ap.add_argument('phase',choices=['register','run']);args=ap.parse_args();torch.set_num_threads(2);main(**vars(args))
