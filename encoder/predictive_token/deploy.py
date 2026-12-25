"""Deploy a plan-conditioned token with causally available observations and a real motor plan."""
import argparse
from pathlib import Path
import numpy as np
import torch
from fit import load_heads
from native import evaluate


class PlanScheduler:
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank;self.path=[];self.second=False;self.plan=None;self.phase=0

    def observe_plan(self,plan):
        if self.phase==0:
            self.plan=torch.as_tensor(plan,device='cuda',dtype=torch.float32)[None]

    def tick(self,t,z,q,prev):
        self.phase=t%16
        self.path.append((z,torch.as_tensor(q,device='cuda').float(),torch.as_tensor(prev,device='cuda').float()))
        self.path=self.path[-32:]
        if self.phase==0:self.second=False;return True,np.nan
        if self.second or self.phase<6:return False,np.nan
        if self.phase==10:request=True;score=np.nan
        elif self.mode=='fixed8':request=self.phase==8;score=np.nan
        else:
            n=16+self.phase;sequence=self.path[-n:];sequence=[sequence[0]]*(n-len(sequence))+sequence
            args=[torch.stack(v)[None] for v in zip(*sequence)]
            score=float(torch.stack([net.scores(*args,self.plan)[0,-1]+.55*(self.phase-8)-cut for net,cut in self.bank]).mean())
            request=score>=0
        if request:self.second=True
        return request,score


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket');p.add_argument('--port',type=int,default=17720)
    a=p.parse_args();evaluate(a.root,a.official,a.socket,a.port,loader=load_heads,scheduler=PlanScheduler,head_source='model.py')
