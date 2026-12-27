"""Outcome regression with task-cross-fitted continuation policies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import fit as expected
from fit import Gate, normalizer


def packed_rows(folder):
    new=np.load(folder/'train_new.npz');old=np.load(folder/'train_old.npz');val=np.load(folder/'val_small.npz')
    key=lambda f:set(f['key'].tolist())
    if key(new)&key(old) or key(new)&key(val) or key(old)&key(val):raise ValueError('Source overlap')
    dest=folder/'train_small.npz'
    with dest.open('wb') as out:
        np.savez_compressed(out,**{k:np.concatenate([old[k],new[k]]) for k in old.files})
    if len(np.load(dest)['y'])!=252:raise ValueError('Training count')


def regressed(net,x,g):
    return (net(x,g)-.5)*24


def fit_head(kind,seed,x,g,target,vx,vg,vt,steps):
    torch.manual_seed(seed);net=Gate(kind);opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.02)
    best=np.inf;trace=[]
    for t in range(steps+1):
        if vx is not None and t%20==0:
            with torch.no_grad():
                pred=regressed(net,vx,vg);metric=float(torch.where(pred>=0,-vt/2,vt/2).mean())
            trace.append([t,metric])
            if metric<best:
                best=metric;state={k:v.detach().clone() for k,v in net.state_dict().items()};selected=t
        if t==steps:break
        ids=torch.randint(len(x),(48,));adv=regressed(net,x[ids],g[ids])
        loss=F.smooth_l1_loss(adv/4,target[ids]/4)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    if vx is not None:net.load_state_dict(state)
    else:selected=steps
    return net.eval(),dict(selected=selected,score='negative reduction in observed held-out node error',trace=trace)


def train(folder):
    packed_rows(folder)
    # The previous panel's model and the expanded-source exact-expectation model
    # use the original architecture and optimizer with no test observations.
    expected.fit(folder)
    x,g,y=expected.tensors(folder/'train_small.npz');vx,vg,vy=expected.tensors(folder/'val_small.npz')
    mu,sd=normalizer(x);x=(x-mu)/sd;vx=(vx-mu)/sd;g=(g-mu[:544])/sd[:544];vg=(vg-mu[:544])/sd[:544]
    task=np.load(folder/'train_small.npz')['task'];ls=sorted(np.unique(task),key=lambda k:sha256(str(k).encode()).hexdigest());fold=np.array([ls.index(k)%4 for k in task])
    def second(x,g,y):
        return x[:,1:].reshape(-1,3,x.size(-1)),g.repeat_interleave(2,0),(y[:,1::2][:,:2]-y[:,:4:2]).reshape(-1)
    sx,sg,sy=second(x,g,y);svx,svg,svy=second(vx,vg,vy)
    def value(y,take):
        a=torch.where(take[:,0],y[:,0],y[:,1]);b=torch.where(take[:,1],y[:,2],y[:,3]);return b-a
    dest=folder/'values_models';dest.mkdir(exist_ok=True)
    for kind in ('signed','direct'):
        for seed in (11,22,33):
            prior=torch.zeros(len(x),2,dtype=torch.bool)
            for held in range(4):
                trainmask=np.repeat(fold!=held,2);testmask=np.repeat(fold==held,2)
                estimator,_=fit_head(kind,seed+100*held,sx[trainmask],sg[trainmask],sy[trainmask],None,None,None,240)
                with torch.no_grad():prior[fold==held]=(regressed(estimator,sx[testmask],sg[testmask])>=0).reshape(-1,2)
            stage2,r2=fit_head(kind,seed,sx,sg,sy,svx,svg,svy,400)
            with torch.no_grad():vt=value(vy,(regressed(stage2,svx,svg)>=0).reshape(-1,2))
            stage1,r1=fit_head(kind,seed,x[:,0],g,value(y,prior),vx[:,0],vg,vt,400)
            destfile=dest/f'{kind}_{seed}.pt'
            torch.save(dict(stage1=stage1.state_dict(),stage2=stage2.state_dict(),mu=mu,sd=sd,kind=kind),destfile)
            (dest/f'{kind}_{seed}.json').write_text(json.dumps(dict(stage1=r1,stage2=r2,folds={k:ls.index(k)%4 for k in ls},sha=sha256(destfile.read_bytes()).hexdigest()),indent=1))
    lock={p.name:sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.pt')}; lock['expected_risk']=sha256((folder/'fit_lock.json').read_bytes()).hexdigest()
    (folder/'values_lock.json').write_text(json.dumps(lock,indent=1))


class ValueOnline:
    def __init__(self,folder,base):
        from closed_reach import Servo
        self.nets={};spec=json.loads((folder/'protocol.json').read_text());self.xy=np.array(spec['commands_xy'])
        with np.load(base/'bank.npz') as d:self.motor=Servo(d['inertia_starts'],d['inertia_effects'],self.xy)
        lock=json.loads((folder/'values_lock.json').read_text())
        for kind in ('signed','direct'):
            self.nets[kind]=[[],[]]
            for seed in (11,22,33):
                p=folder/'values_models'/f'{kind}_{seed}.pt'
                if sha256(p.read_bytes()).hexdigest()!=lock[p.name]:raise ValueError(p)
                ck=torch.load(p,weights_only=True,map_location='cpu');self.mu=ck['mu'];self.sd=ck['sd']
                for i,name in enumerate(('stage1','stage2')):
                    net=Gate(kind);net.load_state_dict(ck[name]);self.nets[kind][i].append(net.eval())
    def advantage(self,kind,x,g,block):
        if kind=='lookahead':
            vals=[]
            for row,goal in zip(x,g):
                z=row[-1,:544];u=row[-1,-7:-5];idx=int(np.square(self.xy-u).sum(1).argmin())
                deltas=self.motor.predicted(z);immediate=self.motor.choose(z,goal,deltas)
                early=z+1.5*deltas[immediate];later=z+deltas[idx]
                other=self.motor.predicted(later);late=later+.5*other[self.motor.choose(later,goal,other)]
                vals.append(np.linalg.norm(late-goal)-np.linalg.norm(early-goal))
            return np.array(vals)
        with torch.no_grad():
            x=(torch.as_tensor(x,dtype=torch.float32)-self.mu)/self.sd;g=(torch.as_tensor(g,dtype=torch.float32)-self.mu[:544])/self.sd[:544]
            return torch.stack([regressed(net,x,g) for net in self.nets[kind][block]]).mean(0).numpy()
    def early(self,kind,x,g,block):
        return bool(self.advantage(kind,x[None],g[None],block)[0]>=0)


def summary(folder,original,base):
    online=ValueOnline(folder,base);old=expected.Online(original);expanded=expected.Online(folder)
    d=np.load(folder/'test_small.npz');src=np.load(folder/'train_small.npz');x=d['x'];g=d['g'];y=d['y'];n=len(x);rows=np.arange(n);tasks=np.unique(d['task'])
    choices={}
    for k in ('signed','direct','lookahead'):
        s=np.stack([online.advantage(k,x[:,j],g,int(j>0)) for j in range(3)],1)
        a=s[:,0]>=0;b=s[rows,np.where(a,1,2)]>=0
        choices[k]=np.where(a,0,2)+np.where(b,0,1)
    for label,m in [('expanded',expanded),('original',old)]:
        for k in ('signed','direct'):
            s=np.stack([m.probabilities(k,x[:,j],g) for j in range(3)],1)
            a=s[:,0]>=.5;b=s[rows,np.where(a,1,2)]>=.5
            choices[label+'_'+k]=np.where(a,0,2)+np.where(b,0,1)
    for j,k in enumerate(('EE','EL','LE','LL','fixed8')):choices[k]=np.full(n,j)
    choices['source_constant']=np.full(n,src['y'][:,:4].mean(0).argmin());choices['hindsight']=y[:,:4].argmin(1)
    actual={k:y[rows,ids] for k,ids in choices.items()};hits={k:a<=5 for k,a in actual.items()}
    actual['random_expected']=y[:,:4].mean(1);hits['random_expected']=(y[:,:4]<=5).mean(1)
    rng=np.random.default_rng(89235);boots=rng.integers(len(tasks),size=(12000,len(tasks)))
    def est(v):
        m=np.array([v[d['task']==t].mean() for t in tasks]);return dict(mean=float(m.mean()),interval=np.quantile(m[boots].mean(1),[.025,.975]).tolist())
    scores={k:dict(mm=est(v),hits=est(hits[k])) for k,v in actual.items()}
    pairs={a+' minus '+b:dict(mm=est(actual[a]-actual[b]),hits=est(hits[a].astype(float)-hits[b].astype(float))) for a in ('signed','direct','lookahead','expanded_signed','original_signed') for b in ('direct','signed','fixed8','source_constant','random_expected','expanded_signed','original_signed') if a!=b}
    verify=np.load(folder/'verify_small.npz');count=0
    for j,k in enumerate(('signed','direct','lookahead')):
        for i,key in enumerate(verify['key']):
            leaf=choices[k][i];assert key==d['key'][i] and verify['finger'][i,j]==d['finger'][i,leaf] and np.array_equal(verify['commands'][i,j],d['commands'][i,leaf]) and verify['y'][i,j]==y[i,leaf];count+=1
    output=dict(new_source_roots=180,total_source_roots=len(src['g']),validation_roots=18,fresh_test_roots=n,task_ids=tasks.tolist(),rates=scores,paired=pairs,online_exact=count,
                informative=int(np.sum((y[:,:4].min(1)<=5)&(y[:,:4].max(1)>5))),mean_best_worst_gap_mm=float(np.ptp(y[:,:4],axis=1).mean()),
                choices={k:v.tolist() for k,v in choices.items()})
    tmp=folder/'summary.part';tmp.write_text(json.dumps(output,indent=1,allow_nan=False));tmp.replace(folder/'summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','summary']);p.add_argument('folder',type=Path);p.add_argument('--original',type=Path);p.add_argument('--base',type=Path);a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=='train':train(a.folder)
    else:summary(a.folder,a.original,a.base)
