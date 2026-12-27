"""Train a shared causal mixer on matched terminal outcomes, audit on unseen task IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Mixer(nn.Module):
    def __init__(self,width,context):
        super().__init__()
        self.context=nn.Linear(context,16)
        self.input=nn.Linear(width,32)
        self.history=nn.GRU(48,32,batch_first=True)
        self.project=nn.Linear(32,2,bias=False)

    def forward(self,history,context,method,expected):
        c=self.context(context).tanh()[:,None].expand(-1,history.size(1),-1)
        h,_=self.history(torch.cat([self.input(history).tanh(),c],-1))
        xy=self.project(h[:,-3:])
        if method.startswith('forecast_'):
            imagined=torch.cat([history[:,:-1],expected[:,None]],1)
            counter,_=self.history(torch.cat([self.input(imagined).tanh(),c],-1))
            projected=self.project(counter[:,-1])
            if method=='forecast_direct':
                return (xy[:,-1]-projected).mean(-1).tanh()
            u=F.normalize(projected-xy[:,-2],dim=-1,eps=1.e-4)
            v=F.normalize(xy[:,-1]-xy[:,-2],dim=-1,eps=1.e-4)
            return u[:,0]*v[:,1]-u[:,1]*v[:,0]
        if method=='signed':
            velocities=F.normalize(xy[:,1:]-xy[:,:-1],dim=-1,eps=1.e-4)
            u,v=velocities.unbind(1)
            return u[:,0]*v[:,1]-u[:,1]*v[:,0]
        return xy[:,-1].mean(-1).tanh()


def fit(rows,feature,method,seed,dest=None,utility=None):
    torch.manual_seed(seed)
    def tensors(row):
        values=np.concatenate([row[feature],row['q'],row['controls']],axis=1)
        values=np.pad(values,((8-len(values),0),(0,0)),mode='edge')
        last=values[-1].copy()
        last[:row[feature].shape[1]]=row.get('expected_'+feature,row[feature][-1])
        return values,np.r_[row['language'],row['plan'].flatten()],last
    x,c,expected=map(lambda data:torch.tensor(np.stack(data),dtype=torch.float32),zip(*(tensors(r) for r in rows)))
    train=torch.tensor([r['part']=='train' and bool(r['eligible']) for r in rows],dtype=torch.bool)
    label=np.stack([r['success'] for r in rows]) if utility is None else utility
    y=torch.tensor(label[:,1].astype(float)-label[:,0].astype(float),dtype=torch.float32)
    mean=x[train].mean((0,1));sd=x[train].std((0,1)).clamp_min(.05)
    x=(x-mean)/sd;expected=(expected-mean)/sd
    cm=c[train].mean(0);cs=c[train].std(0).clamp_min(.05)
    c=(c-cm)/cs
    model=Mixer(x.size(-1),c.size(-1));opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    for _ in range(150):
        pred=model(x[train],c[train],method,expected[train])
        loss=F.smooth_l1_loss(pred,y[train])
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if dest is not None:
        dest.mkdir(exist_ok=True,parents=True)
        torch.save(dict(state=model.state_dict(),x_mean=mean,x_sd=sd,c_mean=cm,c_sd=cs,
                        width=x.size(-1),context=c.size(-1)),dest/f'{feature}_{method}_{seed}.pt')
    with torch.no_grad():
        return model(x,c,method,expected).numpy()


def summarize(rows,score):
    phase=np.asarray([r['part'] for r in rows])
    valid=np.asarray([r['eligible'] for r in rows],bool)
    # Source median defines one deployable threshold; all score ties retain the current plan.
    threshold=float(np.median(score[(phase=='train') & valid]))
    choice=score>threshold
    return choice,threshold


def main(root,out):
    rows=[]
    for path in sorted(root.glob('*.npz')):
        with np.load(path) as f:
            row={k:f[k] for k in f.files}
        row.update({k:str(row[k]) for k in ['part','key','task']});rows.append(row)
    phase=np.array([r['part'] for r in rows]);n=len(rows)
    if {s:int((phase==s).sum()) for s in ['train','val','test']}!={'train':48,'val':16,'test':48}:
        raise ValueError('Incomplete counterfactual panel')
    y=np.stack([r['success'] for r in rows])
    methods={'late':np.zeros(n,bool),'early':np.ones(n,bool),'issued_geo':np.array([r['clock']<=2 for r in rows]),'oracle':y[:,1]>y[:,0]}
    measurements={};thresholds={}
    for feat in ('dino','prediction','straight'):
        kinds=['direct','signed']
        if feat!='dino':kinds+=['forecast_direct','forecast_signed']
        for kind in kinds:
            name=feat+'_'+kind
            scores=np.stack([fit(rows,feat,kind,s,out.parent/'mixers') for s in (11,22,33)])
            measurements[name]=scores.tolist()
            methods[name],thresholds[name]=summarize(rows,scores.mean(0))
        if feat=='dino':continue
        for metric in ('error_','persist_'):
            key=metric+feat
            # Multiple regions can change, aggregate the largest four local discrepancies.
            score=np.array([np.sort(r.get(key,np.zeros(17))[1:])[-4:].mean() for r in rows])
            methods[key],thresholds[key]=summarize(rows,score)
    res={}
    for part in ('train','val','test'):
        s=phase==part
        res[part]=dict(n=int(s.sum()),late_only=int((s&(y[:,0]>y[:,1])).sum()),early_only=int((s&(y[:,1]>y[:,0])).sum()),both=int(y[s].prod(1).sum()),
                       rates={name:dict(success=int(y[s,m[s].astype(int)].sum()),early=int(m[s].sum())) for name,m in methods.items()})
    # Paired task-cluster bootstrap on terminal return. Both physical variants stay in the same cluster.
    t=phase=='test';tasks=np.array([r['task'] for r in rows]);clusters=np.unique(tasks[t])
    bootstrap=np.random.default_rng(48811).integers(len(clusters),size=(12000,len(clusters)))
    contrasts={}
    for a,b in [('straight_signed','straight_direct'),('straight_signed','prediction_signed'),('straight_signed','dino_signed'),('error_straight','persist_straight'),('straight_forecast_signed','straight_forecast_direct'),('straight_forecast_signed','straight_signed')]:
        delta=y[np.arange(n),methods[a].astype(int)]-y[np.arange(n),methods[b].astype(int)]
        per_task=np.array([delta[t&(tasks==i)].mean() for i in clusters])
        contrasts[a+'_minus_'+b]=dict(mean=float(delta[t].mean()),cluster_interval=np.quantile(per_task[bootstrap].mean(1),[.025,.975]).tolist(),task_delta=per_task.tolist())
    payload=dict(partitions=res,thresholds=thresholds,contrasts=contrasts,seeds=[11,22,33],score=measurements,
                 rows=[dict(part=r['part'],key=r['key'],shock=int(r['shock']),eligible=bool(r['eligible']),success=r['success'].tolist()) for r in rows],
                 selection={k:v.astype(int).tolist() for k,v in methods.items()})
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));tmp.replace(out)
    print(json.dumps(res['test'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('features',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args();torch.set_num_threads(1);main(args.features,args.output)
