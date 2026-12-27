"""Threshold physical-prediction innovation using source history, then deploy on novel disturbances."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import native_engine as rt
from policy import Actor
from train_actor import Bank,ROOT,atomic,digest,language

CASES=[(s,t,i) for i in (11,36) for t in (1,4) for s in rt.SUITES]


def pulse(case):
    d=hashlib.sha256(('/'.join(map(str,case))+'/breakdown-v1').encode()).digest()
    return (24,46,65,87)[d[0]%4],d[1]%2,(-.8,.8)[d[2]%2]


def error(q,forecast):
    ee=((q[...,:3]-forecast[...,:3])/.025).square().mean(-1)
    grip=((q[...,6]-q[...,7]-forecast[...,6]+forecast[...,7])/.014).square()
    return (.75*ee+.25*grip).sqrt()


class FutureActor(Actor):
    def plan(self,*args,**kwargs):
        y,q,kl=super().plan(*args,**kwargs);self.forecast=q.float();return y,q,kl


@torch.inference_mode()
def calibrate(root,rep):
    out=root/'breakdown';out.mkdir(exist_ok=True)
    dst=out/(rep+'_11.json')
    if dst.exists():return
    checkpoint=root/'models'/(rep+'_11.pt');receipt=json.loads(checkpoint.with_suffix('.json').read_text())
    if digest(checkpoint)!=receipt['weight']:raise ValueError('Motor identity')
    actor=Actor().cuda().eval();actor.load_state_dict(torch.load(checkpoint,weights_only=True))
    lang=language(root);splits=json.loads((root/'data/design.json').read_text())['splits']
    errors={}
    for split in ('train','validation'):
        bank=Bank(root,splits[split],rep);es=[]
        start=torch.cat([torch.arange(i,i+n-19,13,device='cuda') for i,n in bank.ranges if n>=20])
        for k in start.split(192):
            v,q,p,task,_,future,_=bank.index(k)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=actor.observe(v,q,p,lang[task]);_,pred,_=actor.plan(h)
            es.append(error(future,q[:,-1:]+actor.qs*pred.float())[:,6:15].cpu().numpy())
        errors[split]=np.concatenate(es)
    med=np.median(errors['train'],axis=0);mad=np.median(abs(errors['train']-med),axis=0).clip(.01)
    vals=(errors['validation']-med)/mad
    def select(t):
        allow=vals>t;allow[:,-1]=True;return np.argmax(allow,axis=1)+6
    grid=np.unique(np.quantile(vals[:,0:8],np.linspace(0,1,401)))
    _,thr=min((abs(select(t).mean()-10),float(t)) for t in grid)
    atomic(dst,dict(median=med.tolist(),mad=mad.tolist(),threshold=thr,calibration_count=len(vals),
                    average_phase=float(np.mean(select(thr))),actor=receipt['weight'],protocol=digest(Path(__file__).with_name('BREAKDOWN.md'))))


class LiveEpisode(rt.Episode):
    def action(self,obs):
        t=len(self.a);phase=t%20;q=torch.as_tensor(obs['state'],device='cuda',dtype=torch.float32)
        if self.b.mode=='live' and 6<=phase<=14 and self.calls[-1]==t-phase:
            pred=self.ref[phase]
            value=(error(q,pred)-self.b.median[phase-6])/self.b.mad[phase-6]
            self.clock=lambda hist:value.expand(1,hist.shape[1])
        out=super().action(obs)
        if self.calls[-1]==t:
            self.ref=q[None,:]+self.b.actor.forecast[0]*self.b.actor.qs
        self.a[-1]=self.proposed[-1].copy()
        onset,axis,val=pulse(self.case)
        if self.stress and onset<=t<onset+6:self.a[-1][axis]=val
        return self.a[-1]


def run(mode):
    import time
    if mode=='fit':
        for rep in ('dino','straight'):
            while not (ROOT/'models'/f'{rep}_11.json').exists():time.sleep(8)
            calibrate(ROOT,rep)
        return
    rt.Episode=LiveEpisode
    native=rt.Native(ROOT,18745)
    try:
        for rep in ('dino','straight'):
            while not (ROOT/'native'/f'{rep}_11.complete').exists():time.sleep(8)
            b=rt.Assets(ROOT,rep,11);b.actor=FutureActor().cuda().eval()
            b.actor.load_state_dict(torch.load(ROOT/'models'/f'{rep}_11.pt',weights_only=True))
            cal=ROOT/'breakdown'/(rep+'_11.json');spec=json.loads(cal.read_text())
            b.median=torch.tensor(spec['median'],device='cuda');b.mad=torch.tensor(spec['mad'],device='cuda')
            b.spec_hash=hashlib.sha256((b.spec_hash+digest(cal)+digest(Path(__file__))).encode()).hexdigest()
            for kind in ('fixed','signed','direct','live'):
                b.mode=kind
                if kind=='live':gate,th,sha=None,spec['threshold'],digest(cal)
                else:gate,th,sha=b.clock(kind,'episodic')
                for stress in (False,True):
                    native.run(b,kind,gate,th,sha,CASES,ROOT/'native/breakdown'/f'{rep}_11_{kind}_{int(stress)}',stress=stress)
    finally:native.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','native']);run(p.parse_args().mode)
