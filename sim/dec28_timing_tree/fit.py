"""Differentiate terminal outcomes through a complete two-decision scenario tree."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def compact(root):
    cfg=json.loads((root/'protocol.json').read_text())
    for split in ('train','val','test','verify'):
        cases=[c for c in cfg['cases'] if c['split']==('test' if split=='verify' else split)]
        if split=='verify':cases=cases[:8]
        if not all((root/split/(r['key']+'.npz')).is_file() for r in cases):continue
        out=root/(split+'_small.npz')
        if out.is_file():continue
        hist=[];goal=[];err=[];finger=[];commands=[]
        for c in cases:
            with np.load(root/split/(c['key']+'.npz')) as f:
                if split!='verify':
                    if list(f['arms'])!=['EE','EL','LE','LL','fixed8']:raise ValueError(c)
                    hist.append(np.stack([f['history'][0,0],f['history'][0,1],f['history'][2,1]]))
                goal.append(f['goal_z']);err.append(np.linalg.norm(f['final_q'][:,:3]-f['target_q'][:3],axis=1)*1000)
                finger.append(f['end_fingerprint']);commands.append(f['commands'])
        with out.with_suffix('.partial').open('wb') as fh:
            np.savez_compressed(fh,x=np.array(hist),g=np.array(goal),y=np.array(err),finger=np.array(finger),commands=np.array(commands),task=[r['suite']+'_'+str(r['task']) for r in cases],key=[r['key'] for r in cases])
        out.with_suffix('.partial').replace(out)


class Gate(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.visual=nn.Linear(544,24)
        self.context=nn.Linear(544,16)
        self.gru=nn.GRU(24+16+15,32,batch_first=True)
        self.plane=nn.Linear(32,4)
        self.bias=nn.Parameter(torch.zeros(()))
        self.gain=nn.Parameter(torch.tensor(0.0))

    def forward(self,x,g):
        v=self.visual(x[:,:,:544]).tanh()
        goal=self.context(g[:,None]-x[:,:,:544]).tanh()
        h=self.gru(torch.cat((v,goal,x[:,:,544:]),-1))[0]
        p=self.plane(h)
        if self.kind=='direct':
            s=p[:,-1].mean(-1).tanh()
        else:
            uv=F.normalize((p[:,1:]-p[:,:-1]).reshape(-1,2,2,2),dim=-1,eps=1e-4)
            u,v=uv.unbind(1);s=(u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]).mean(1)
        return (self.bias+(F.softplus(self.gain)+1)*s*3).sigmoid()


def tensors(file):
    with np.load(file) as d:return tuple(torch.from_numpy(d[k]).float() for k in ('x','g','y'))


def normalizer(x):
    source=x.flatten(0,2)
    return source.mean(0),source.std(0).clamp_min(.01)


def prob(net,x,g):
    n=len(x);return net(x.flatten(0,1),g[:,None].expand(-1,3,-1).reshape(n*3,-1)).reshape(n,3)


def masses(p):
    a,b,c=p.unbind(-1)
    return torch.stack((a*b,a*(1-b),(1-a)*c,(1-a)*(1-c)),1)


def fit(root):
    x,g,y=tensors(root/'train_small.npz');vx,vg,vy=tensors(root/'val_small.npz')
    mu,sd=normalizer(x);x=(x-mu)/sd;g=(g-mu[:544])/sd[:544];vx=(vx-mu)/sd;vg=(vg-mu[:544])/sd[:544]
    risks=y[:,:4]/20;risks-=risks.mean(1,keepdim=True);dest=root/'models';dest.mkdir(exist_ok=True)
    for seed in (11,22,33):
        for kind in ('direct','signed'):
            torch.manual_seed(seed);net=Gate(kind);opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.02);best=np.inf;log=[]
            for step in range(401):
                if step%20==0:
                    with torch.no_grad():
                        testp=prob(net,vx,vg);loss=float((masses(testp)*vy[:,:4]).sum(1).mean())
                    log.append([step,loss])
                    if loss<best:
                        best=loss;weights={k:v.detach().clone() for k,v in net.state_dict().items()};selected=step
                if step==400:break
                ix=torch.randint(len(x),(32,));p=prob(net,x[ix],g[ix]);w=masses(p)
                loss=(w*risks[ix]).sum(1).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            torch.save(dict(weights=weights,mu=mu,sd=sd,kind=kind),dest/f'{kind}_{seed}.pt')
            (dest/f'{kind}_{seed}.json').write_text(json.dumps(dict(seed=seed,selected_update=selected,validation_expected_mm=best,validation_trace=log)))
    lock={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.pt'))}
    lock['training']=sha256((root/'train_small.npz').read_bytes()).hexdigest();lock['validation']=sha256((root/'val_small.npz').read_bytes()).hexdigest()
    (root/'fit_lock.json').write_text(json.dumps(lock,indent=1))


class Online:
    def __init__(self,root):
        self.nets={}
        lock=json.loads((root/'fit_lock.json').read_text())
        for k in ('signed','direct'):
            ns=[]
            for seed in (11,22,33):
                p=root/'models'/f'{k}_{seed}.pt'
                if sha256(p.read_bytes()).hexdigest()!=lock[p.name]:raise ValueError(p)
                ck=torch.load(p,weights_only=True,map_location='cpu');self.mu=ck['mu'];self.sd=ck['sd']
                net=Gate(k);net.load_state_dict(ck['weights']);ns.append(net.eval())
            self.nets[k]=ns
    @torch.no_grad()
    def probabilities(self,k,x,g):
        x=(torch.as_tensor(x,dtype=torch.float32)-self.mu)/self.sd
        g=(torch.as_tensor(g,dtype=torch.float32)-self.mu[:544])/self.sd[:544]
        return torch.stack([net(x,g) for net in self.nets[k]]).mean(0).numpy()
    def early(self,k,x,g):
        return bool(self.probabilities(k,x[None],g[None])[0]>=.5)


def summary(root):
    pk=Online(root)
    src=np.load(root/'train_small.npz');d=np.load(root/'test_small.npz')
    n=len(d['g']);ix=np.arange(n);y=d['y'];ids={};choices={};conditions=np.array([int(k[-1]) for k in d['key']])
    const=int(src['y'][:,:4].mean(0).argmin());tasks=np.unique(d['task'])
    for k in ('signed','direct'):
        scores=np.stack([pk.probabilities(k,d['x'][:,j],d['g']) for j in range(3)],1)
        a=scores[:,0]>=.5;b=scores[ix,np.where(a,1,2)]>=.5
        ids[k]=np.where(a,0,2)+np.where(b,0,1);choices[k]=dict(probabilities=scores.tolist(),leaf=ids[k].tolist())
    for j,k in enumerate(['EE','EL','LE','LL','fixed8']):ids[k]=np.full(n,j)
    ids['source_constant']=np.full(n,const);ids['hindsight']=y[:,:4].argmin(1)
    vals={k:y[ix,v] for k,v in ids.items()};vals['random_expected']=y[:,:4].mean(1)
    success={k:(y[ix,v]<=5).astype(float) for k,v in ids.items()};success['random_expected']=(y[:,:4]<=5).mean(1)
    taskdraw=np.random.default_rng(3291).integers(len(tasks),size=(12000,len(tasks)))
    def estimate(v):
        a=np.array([v[d['task']==t].mean() for t in tasks]);return dict(mean=float(a.mean()),interval=np.quantile(a[taskdraw].mean(1),[.025,.975]).tolist())
    out={k:dict(error_mm=estimate(v),within_5mm=estimate(success[k]),early_choices=[int(np.isin(ids[k],[0,1]).sum()),int(np.isin(ids[k],[0,2]).sum())] if k in ('signed','direct') else None,
              by_condition=[float(v[conditions==j].mean()) for j in range(3)]) for k,v in vals.items()}
    pairs={a+'_minus_'+b:dict(mm=estimate(vals[a]-vals[b]),hits=estimate(success[a]-success[b])) for a in ('signed','direct','hindsight') for b in ('direct','fixed8','source_constant','random_expected') if a!=b}
    result=dict(goal_requests=n,initializations=44,instructions=len(tasks),labels_train=72,validation=18,constant=['EE','EL','LE','LL'][const],rates=out,paired=pairs,
                some_leaf_hit_and_some_missed=int(np.sum((y[:,:4].min(1)<=5)&(y[:,:4].max(1)>5))),mean_best_worst_gap_mm=float(np.ptp(y[:,:4],axis=1).mean()),choices=choices)
    if (root/'verify_small.npz').is_file():
        v=np.load(root/'verify_small.npz');checks=[]
        for j,k in enumerate(('signed','direct')):
            for i,key in enumerate(v['key']):
                assert key==d['key'][i];leaf=ids[k][i]
                checks.append(np.array_equal(v['commands'][i,j],d['commands'][i,leaf]) and v['finger'][i,j]==d['finger'][i,leaf] and v['y'][i,j]==y[i,leaf])
        if not all(checks):raise ValueError('Selected online trajectory differed from registered physical leaf')
        result['online_exact']=len(checks)
    tmp=root/'summary.part';tmp.write_text(json.dumps(result,indent=1,allow_nan=False));tmp.replace(root/'summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['compact','fit','summary']);p.add_argument('folder',type=Path);a=p.parse_args()
    torch.set_num_threads(1);{'compact':compact,'fit':fit,'summary':summary}[a.phase](a.folder)
