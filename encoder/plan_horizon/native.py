"""Native execution of three plan-only clocks; an independent fixed8 handshakes across workers."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from motor_runner import evaluate
from study import CostHead,features,choose


def load(root):
    lock=json.loads((root/'heads/lock.json').read_text())
    bank={k:lock[k] for k in ('valley','direction')};nets=[]
    for seed in (11,22,33):
        p=root/'heads'/f'plan_{seed}.pt'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=lock[str(seed)]['sha256']:raise ValueError('Planning baseline changed')
        m=CostHead().eval();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));nets.append(m)
    bank['plan_only']=nets
    return bank


class Schedule:
    needs_scene=False
    def __init__(self,mode,params):
        self.mode=mode;self.params=params;self.age=0;self.duration=8

    def tick(self,t,z,q,a):
        self.age=t%16
        return self.age==0 or self.age==self.duration,float(self.duration)

    def observe_plan(self,plan):
        if self.age!=0:return
        if self.mode=='fixed8':self.duration=8
        elif self.mode=='plan_only':
            p=torch.as_tensor(plan)[None]
            self.duration=6+int(torch.stack([n(p) for n in self.params]).mean(0).argmin(1))
        else:
            x=features(plan[None])[self.mode]
            self.duration=6+int(choose(x,self.params['weight'],self.params['threshold'])[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket');p.add_argument('--port',type=int,default=17810)
    a=p.parse_args();evaluate(a.root,a.official,a.socket,a.port,loader=load,scheduler=Schedule,head_source='study.py')
