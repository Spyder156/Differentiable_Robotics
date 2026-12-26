"""Matched contextual bandit policies trained on both measured native branch rewards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES=('scalar','signed','direct')
SEEDS=(11,22,33)


class Clock(nn.Module):
    def __init__(self, mode, plan):
        super().__init__()
        self.mode=mode
        self.plan=plan
        self.project=nn.Linear(271,48)
        self.command=nn.Linear(70,48,bias=False)
        self.history=nn.GRU(48,48,batch_first=True)
        self.state=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,32),nn.Tanh())
        self.readout=nn.Linear(32,1)
        self.scale=nn.Parameter(torch.tensor(1.0))
        self.offset=nn.Parameter(torch.tensor(0.0))

    def forward(self,x,p):
        tokens=self.project(x)
        if self.plan:
            # The currently executing ten-command motor plan was issued six ticks ago.
            # Do not make it visible earlier in the recorded history.
            known=(torch.arange(x.size(1),device=x.device)>=x.size(1)-7).float()[None,:,None]
            tokens=tokens+known*self.command(p.flatten(1))[:,None]
        h=self.state(self.history(tokens.tanh())[0])
        if self.mode=='direct':
            return self.readout(h[:,-1]).squeeze(-1)
        turns=[]
        for lag in (2,4):
            u=F.normalize(h[:,-1-lag]-h[:,-1-2*lag],dim=1,eps=1e-5)
            v=F.normalize(h[:,-1]-h[:,-1-lag],dim=1,eps=1e-5)
            if self.mode=='signed':
                turns.append(self.readout(F.normalize(v-u,dim=1,eps=1e-5)).squeeze(-1))
            else:
                turns.append(1-(u*v).sum(1))
        return torch.stack(turns).mean(0)*self.scale+self.offset


def threshold(scores,utility):
    options=np.r_[np.nextafter(scores.min(),-np.inf),np.unique(scores)]
    def value(th):
        early=scores>th
        return (np.mean(np.where(early,utility[:,0],utility[:,1])),-abs(early.mean()-.5),-abs(th))
    return float(max(options,key=value))


def train(data,out):
    torch.set_num_threads(1)
    tr=(data['split']=='train') & data['reached']; va=(data['split']=='calibration') & data['reached']
    x=torch.tensor(data['x'],dtype=torch.float32);p=torch.tensor(data['p'],dtype=torch.float32)
    mean=x[tr].mean((0,1));std=x[tr].std((0,1)).clamp_min(.003)
    pm=p[tr].mean((0,1));ps=p[tr].std((0,1)).clamp_min(.003)
    x=((x-mean)/std).clamp(-6,6);p=((p-pm)/ps).clamp(-6,6)
    utility=torch.tensor(data['utility'][tr],dtype=torch.float32)
    delta=utility[:,0]-utility[:,1]
    weight=delta.abs().mean().clamp_min(.001)
    lock={}
    for mode in MODES:
        for plan in (False,True):
            weights=[];score=[]
            for seed in SEEDS:
                torch.manual_seed(seed)
                m=Clock(mode,plan)
                opt=torch.optim.AdamW(m.parameters(),lr=.0008)
                rng=np.random.default_rng(seed)
                for _ in range(160):
                    sample=rng.choice(len(delta),32,replace=False)
                    logit=m(x[tr][sample],p[tr][sample])
                    # Exact expectation of the two available rewards for a stochastic policy.
                    loss=-(logit.sigmoid()*delta[sample]).mean()/weight+.015*logit.square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                with torch.no_grad():score.append(m(x[va],p[va]).numpy())
                weights.append(m.state_dict())
            th=threshold(np.mean(score,axis=0),data['utility'][va])
            path=out/f"{mode}_{int(plan)}.pt"
            torch.save(dict(mode=mode,plan=plan,weights=weights,threshold=th,mean=mean,std=std,pm=pm,ps=ps),path)
            lock[path.name]=sha256(path.read_bytes()).hexdigest()
    (out/'lock.json').write_text(json.dumps(dict(seeds=SEEDS,stats=lock),indent=2))


def summarize(diff,group):
    labels=np.unique(group)
    avg=np.array([np.mean(diff[group==s]) for s in labels])
    rng=np.random.default_rng(2711)
    boot=rng.choice(avg,size=(10000,len(avg))).mean(1)
    return dict(paired_task_mean=float(avg.mean()),task_interval=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((diff>0).sum()),losses=int((diff<0).sum()))


@torch.inference_mode()
def evaluate(d,out):
    torch.set_num_threads(1)
    policy={}; seed_votes={}; lock=json.loads((out/'lock.json').read_text())
    for f,sha in lock['stats'].items():
        path=out/f
        assert sha256(path.read_bytes()).hexdigest()==sha
        ck=torch.load(path,weights_only=True,map_location='cpu')
        x=((torch.tensor(d['x'])-ck['mean'])/ck['std']).clamp(-6,6)
        p=((torch.tensor(d['p']).float()-ck['pm'])/ck['ps']).clamp(-6,6)
        score=[]
        for w in ck['weights']:
            m=Clock(ck['mode'],ck['plan']).eval();m.load_state_dict(w)
            score.append(m(x,p).numpy())
        name=path.stem
        policy[name]=np.mean(score,axis=0)>ck['threshold']
        seed_votes[name]=np.array(score)>ck['threshold']
    # Transplant the signed decisions across starts within each held-out task (same vote count).
    donor=policy['signed_1'].copy()
    for task in np.unique(d['group']):
        for split in np.unique(d['split']):
            idx=np.flatnonzero((d['group']==task)&(d['split']==split)&d['reached'])
            if len(idx):donor[idx]=np.roll(donor[idx],1)
    policy.update(fixed_early=np.ones(len(donor),bool),fixed_late=np.zeros(len(donor),bool),donor_signed=donor)
    reports={}
    for split in ['train','calibration','gate_heldout','motor_known_long']:
        i=d['split']==split
        y=d['success'][i].astype(int);step=d['steps'][i];reached=d['reached'][i]
        arms={};solves={}
        for name,select in policy.items():
            early=select[i]
            solves[name]=np.where(early,y[:,0],y[:,1])
            per_seed=[]
            for votes in seed_votes.get(name,[]):
                per_seed.append(int(np.where(votes[i],y[:,0],y[:,1]).sum()))
            arms[name]=dict(solves=int(solves[name].sum()),calls_early=int((early&reached).sum()),
                            steps=int(np.where(early,step[:,0],step[:,1]).sum()),single_seed_solutions=per_seed)
        reports[split]=dict(n=int(i.sum()),reached=int(reached.sum()),informative=int((y[:,0]!=y[:,1]).sum()),
                            oracle=int(y.max(1).sum()),arms=arms,
                            signed_vs={k:summarize(solves['signed_1']-v,d['group'][i]) for k,v in solves.items() if k!='signed_1'})
    (out/'report.json').write_text(json.dumps(reports,indent=2))
    print({k:{a:s['solves'] for a,s in v['arms'].items()} for k,v in reports.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('train','evaluate'));cli.add_argument('data',type=Path);cli.add_argument('out',type=Path)
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data) as d:
        (train if a.stage=='train' else evaluate)(d,a.out)
