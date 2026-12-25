"""Source-calibrated plan-only and kinematic boundaries using the released motor's own predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CostHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(70,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5))
        self.register_buffer('mean',torch.zeros(7));self.register_buffer('sd',torch.ones(7))

    def forward(self,plan):
        x=((plan-self.mean)/self.sd).clamp(-6,6)
        return self.net(x.flatten(1))


def labels(root,split):
    rows=[r for r in json.loads((root/'protocol.json').read_text())['windows'] if r['split']==split]
    data=[]
    for r in rows:
        with np.load(root/'costs'/(r['name']+'.npz')) as z:data.append((z['plans'][0],z['cost']))
    p,c=[np.stack(a).astype(np.float32) for a in zip(*data)]
    return rows,p,c


def features(plans):
    v=plans[...,:3];speed=np.linalg.norm(v,axis=-1);width=np.maximum(np.median(speed,axis=1),.02)
    slows=[];turns=[]
    for age in range(6,10):
        i=age-1
        left=speed[:,max(0,i-2):i].mean(1);right=speed[:,i+1:min(10,i+3)].mean(1)
        slows.append((.5*(left+right)-speed[:,i])/width)
        a=v[:,max(0,i-2):i+1].sum(1);b=v[:,i+1:min(10,i+4)].sum(1)
        length=np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-6)
        turns.append((1-(a*b).sum(1)/length)/2)
    return {'valley':np.stack(slows,1),'direction':np.stack(turns,1)}


def choose(signal,weight,threshold):
    age=np.arange(6,10)[None,:]
    return np.pad(signal+weight*(age-8)>=threshold,((0,0),(0,1)),constant_values=True).argmax(1)


def seal(root,donor):
    root.mkdir(exist_ok=True);p=root/'protocol.json'
    spec=dict(protocol=hashlib.sha256((donor/'protocol.json').read_bytes()).hexdigest(),design=hashlib.sha256((root/'code/README.md').read_bytes()).hexdigest(),
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),training_window_count=240,validation_window_count=54,seeds=[11,22,33],
        controls=['valley','direction','plan_only','fixed8','hindsight'])
    value=json.dumps(spec,sort_keys=True)
    if p.exists() and p.read_text()!=value:raise ValueError('Plan-only control changed')
    p.write_text(value)


def fit(root,donor):
    tr,p,c=labels(donor,'train');va,pv,cv=labels(donor,'calibration');fs=features(p);fv=features(pv)
    locked={};ids=np.arange(len(c));vi=np.arange(len(cv))
    for k,x in fs.items():
        thresholds=np.r_[np.quantile(x,np.arange(.05,1,.05)),0.]
        candidates=[]
        for w in (0.,.05,.15,.30,.60):
            for threshold in thresholds:
                durations=choose(x,w,threshold);score=float(c[ids,durations].mean())
                candidates.append((score,abs(float(durations.mean())-2),w,float(threshold)))
        short=sorted(candidates)[:5]
        def cal(row):
            _,_,w,cut=row;d=choose(fv[k],w,cut)
            return float(cv[vi,d].mean()),abs(float(d.mean())-2),w,cut
        score,_,w,cut=min(cal(row) for row in short)
        locked[k]=dict(weight=w,threshold=cut,validation_cost=score)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    pt=torch.as_tensor(p,device=dev);cost=torch.as_tensor(c,device=dev);val=torch.as_tensor(pv,device=dev)
    t=cost-cost.mean(1,keepdim=True);s=t.abs().median().clamp_min(.002);t=(t/s).clamp(-10,10)
    for seed in (11,22,33):
        torch.manual_seed(seed);net=CostHead().to(dev);net.mean.copy_(pt.mean((0,1)));net.sd.copy_(pt.std((0,1)).clamp_min(.01))
        opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.003);best=None
        for step in range(1,301):
            j=torch.randint(len(pt),(48,),device=dev);pred=net(pt[j]);loss=F.smooth_l1_loss(pred,t[j])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step in (50,150,300):
                with torch.no_grad():d=net(val).argmin(1).cpu().numpy()
                merit=(float(cv[vi,d].mean()),step)
                if best is None or merit<best:
                    best=merit;torch.save(net.state_dict(),root/f'plan_{seed}.pt')
        locked[str(seed)]=dict(validation_cost=best[0],step=best[1],sha256=hashlib.sha256((root/f'plan_{seed}.pt').read_bytes()).hexdigest())
    (root/'lock.json').write_text(json.dumps(locked,indent=2))


@torch.no_grad()
def evaluate(root,donor):
    lock=json.loads((root/'lock.json').read_text());rows,p,c=labels(donor,'test');fs=features(p)
    d={k:choose(x,lock[k]['weight'],lock[k]['threshold']) for k,x in fs.items()}
    nets=[]
    for seed in (11,22,33):
        path=root/f'plan_{seed}.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=lock[str(seed)]['sha256']:raise ValueError('Plan-only checkpoint changed')
        net=CostHead().eval();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));nets.append(net)
    pred=torch.stack([net(torch.as_tensor(p)) for net in nets]).mean(0)
    d.update(plan_only=pred.argmin(1).numpy(),fixed8=np.full(len(rows),2),hindsight=c.argmin(1))
    i=np.arange(len(rows));results={}
    for k,sel in d.items():
        delta=c[i,sel]-c[:,2]
        mean=np.array([delta[[j for j,r in enumerate(rows) if r['task']==task]].mean() for task in sorted({r['task'] for r in rows})])
        sampled=np.random.default_rng(251225).choice(mean,(6000,len(mean))).mean(1)
        results[k]=dict(n=len(rows),mean=float(c[i,sel].mean()),durations=np.bincount(sel,minlength=5).tolist(),
            task_delta_vs_fixed=float(mean.mean()),task_95=np.quantile(sampled,[.025,.975]).tolist(),choices=sel.tolist())
    (root/'test.json').write_text(json.dumps(results,indent=2));print({k:r['mean'] for k,r in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('donor',type=Path);p.add_argument('stage',choices=['seal','fit','evaluate'])
    a=p.parse_args();{'seal':seal,'fit':fit,'evaluate':evaluate}[a.stage](a.root,a.donor)
