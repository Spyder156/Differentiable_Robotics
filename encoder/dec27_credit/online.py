"""Deploy frozen contextual-bandit clocks with a released motor and verify repeated equal-budget decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from clock import Clock


def load(root):
    bank={}
    digest=json.loads((root/'heads/lock.json').read_text())['stats']
    protocol=json.loads((root/'protocol.json').read_text())
    for mode in protocol['modes']:
        if mode=='fixed8':continue
        name='signed_1' if mode=='shift_signed' else mode.split('-')[0]
        path=root/'heads'/(name+'.pt')
        if sha256(path.read_bytes()).hexdigest()!=digest[path.name]:raise ValueError('Changed checkpoint')
        ck=torch.load(path,weights_only=True,map_location='cuda')
        weights=ck.pop('weights')
        if '-' in mode:
            seed=int(mode.split('-')[1]);weights=[weights[(11,22,33).index(seed)]]
        models=[]
        for state in weights:
            net=Clock(ck['mode'],ck['plan']).cuda().eval();net.load_state_dict(state);models.append(net)
        bank[mode]=(models,ck)
    return bank


class Online:
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank
        self.hist=[];self.plan=None;self.cut=8;self.previous_cut=8

    def observe_plan(self,plan):
        self.plan=torch.as_tensor(plan,device='cuda').float()[None]

    def tick(self,t,z,q,a):
        self.hist.append(torch.cat([z,torch.as_tensor(np.r_[q,a],device=z.device).float()]))
        self.hist=self.hist[-16:]
        phase=t%16
        if phase==0:
            self.cut=8
            return True,np.nan
        score=np.nan
        if t>=16 and phase==6 and self.mode!='fixed8':
            models,ck=self.bank
            x=torch.stack(self.hist)[None];p=self.plan
            x=((x-ck['mean'])/ck['std']).clamp(-6,6)
            p=((p-ck['pm'])/ck['ps']).clamp(-6,6)
            score=float(torch.stack([m(x,p) for m in models]).mean())-ck['threshold']
            predicted=6 if score>0 else 10
            self.cut=self.previous_cut if self.mode=='shift_signed' else predicted
            self.previous_cut=predicted
        return phase==self.cut,score


if __name__=='__main__':
    from native import evaluate
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket')
    a=p.parse_args();evaluate(a.root,a.official,a.socket,20510,loader=load,scheduler=Online,head_source='clock.py')
