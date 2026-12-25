"""Fit matched outcome-trained boundary readouts and evaluate their frozen decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EXPECTED = dict(train=120, calibration=24, test=60, novel_suite=20)


def rows(root,split,labels):
    result=[]
    for path in sorted((root/'results').glob('*.npz')):
        with np.load(path) as z:
            if str(z['split'])!=split:continue
            row=dict(key=path.stem,group=f"{str(z['suite'])}_{int(z['task'])}",reached=bool(z['reached']))
            if row['reached'] and not str(z['digest']):raise ValueError('Unverified native fork')
            x=np.concatenate([z['z'],z['q'],z['prev_action']],axis=1).astype('float32')
            row['x']=x[-16:]
            if labels:row['y']=z['success'].astype(int)
        result.append(row)
    return result


class Head(nn.Module):
    def __init__(self,d,method):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(d,32),nn.LayerNorm(32),nn.Tanh())
        self.mix=nn.GRU(32,32,batch_first=True)
        self.frame=nn.Sequential(nn.Linear(32,24),nn.LayerNorm(24))
        self.scalar=nn.Linear(24,1) if method=='free' else None

    def forward(self,x):
        h,_=self.mix(self.input(x))
        h=self.frame(h)
        if self.scalar is not None:return self.scalar(h[:,-1]).squeeze(-1)
        scores=[]
        for lag in (2,4):
            v=h[:,lag:]-h[:,:-lag]
            turns=1-F.cosine_similarity(v[:,lag:],v[:,:-lag],dim=-1,eps=1e-6)
            scores.append(turns[:,-6:].amax(1))
        return 3*(torch.stack(scores).mean(0)-1)


def tensor(data):
    return torch.tensor(np.stack([r['x'] for r in data]),device='cuda')


def fit(root):
    output=root/'models';output.mkdir(exist_ok=True)
    if (output/'lock.json').exists():return
    train=[r for r in rows(root,'train',True) if r['reached']]
    cal=[r for r in rows(root,'calibration',True) if r['reached']]
    x=tensor(train);y=np.stack([r['y'] for r in train])
    # Train normalization has no access to calibration or evaluation histories.
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.001)
    xv=((tensor(cal)-mu)/sd).clamp(-6,6);x=((x-mu)/sd).clamp(-6,6)
    delta=torch.tensor(y[:,0]-y[:,1],device=x.device).float()
    cal_y=np.stack([r['y'] for r in cal]);record={}
    for mode in ('geometry','free'):
        checkpoints=[];validation=[]
        for seed in (11,22,33):
            torch.manual_seed(seed)
            model=Head(x.shape[-1],mode).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01)
            for _ in range(180):
                v=model(x)
                # Native terminal payoff is equal on many trials. A tie targets equal value.
                loss=F.smooth_l1_loss(torch.tanh(v),delta)
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            model.eval()
            with torch.no_grad():validation.append(model(xv).cpu().numpy())
            checkpoints.append({k:v.detach().cpu() for k,v in model.state_dict().items()})
        v=np.stack(validation).mean(0)
        cuts=np.r_[v.min()-1,np.unique(v),v.max()+1]
        # Select a deployable threshold maximizing successes on calibration alone, then nearest balanced use.
        def merit(c):
            early=v>c
            return (int(np.where(early,cal_y[:,0],cal_y[:,1]).sum()),-abs(float(early.mean())-.5))
        threshold=float(max(cuts,key=merit))
        file=output/(mode+'.pt')
        torch.save(dict(weights=checkpoints,mu=mu.cpu(),sd=sd.cpu(),threshold=threshold),file)
        record[mode]=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),threshold=threshold)
    (output/'lock.json').write_text(json.dumps(dict(methods=record,train=len(train),calibration=len(cal),
                                train_discordant=int((y[:,0]!=y[:,1]).sum())),indent=2))


def interval(d,groups):
    groups=np.array(groups);g=np.array([d[groups==s].mean() for s in np.unique(groups)])
    b=np.random.default_rng(1121).choice(g,(10000,len(g))).mean(1)
    return [float(g.mean()),*np.quantile(b,[.025,.975]).tolist()]


@torch.inference_mode()
def evaluate(root):
    modeldir=root/'models';spec=json.loads((modeldir/'lock.json').read_text())
    report={}
    for split in ('train','calibration','test','novel_suite'):
        data=rows(root,split,False);valid=[r for r in data if r['reached']]
        if len(data)!=EXPECTED[split]:raise ValueError('Incomplete '+split)
        x=tensor(valid);ledger={}
        for mode in ('geometry','free'):
            file=modeldir/(mode+'.pt')
            assert hashlib.sha256(file.read_bytes()).hexdigest()==spec['methods'][mode]['sha256']
            ck=torch.load(file,weights_only=True,map_location='cuda');vs=[]
            for w in ck['weights']:
                m=Head(x.shape[-1],mode).cuda().eval();m.load_state_dict(w)
                vs.append(m(((x-ck['mu'])/ck['sd']).clamp(-6,6)).cpu().numpy())
            bit=np.stack(vs).mean(0)>ck['threshold']
            ledger[mode]=dict(zip([r['key'] for r in valid],map(bool,bit)))
        (modeldir/(split+'_decisions.json')).write_text(json.dumps(ledger))
        labeled=rows(root,split,True)
        y=np.stack([r['y'] for r in labeled]);groups=[r['group'] for r in labeled]
        arms={}
        for k,choice in ledger.items():
            a=np.array([choice.get(r['key'],False) for r in labeled])
            arms[k]=np.where(a,y[:,0],y[:,1])
        report[split]=dict(n=len(y),reached=len(valid),early=int(y[:,0].sum()),late=int(y[:,1].sum()),
                           oracle=int(y.max(1).sum()),early_only=int((y[:,0]>y[:,1]).sum()),
                           late_only=int((y[:,1]>y[:,0]).sum()),success={k:int(z.sum()) for k,z in arms.items()},
                           geometry_minus_free=interval(arms['geometry']-arms['free'],groups))
    (root/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    def wait_for(splits):
        while any(len(rows(a.root,s,False))!=EXPECTED[s] for s in splits):time.sleep(30)
    wait_for(['train','calibration']);fit(a.root)
    wait_for(['test','novel_suite']);evaluate(a.root)
