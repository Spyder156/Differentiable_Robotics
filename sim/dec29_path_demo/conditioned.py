"""Learn renewal from the active path and compare durations with an identical frozen motor."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study import Episodes,Policy,V,TOTAL,HIGH,LOW,HISTORY,SEEDS,digest

class ActivePlan(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.plan=nn.Sequential(nn.Linear(18*7,128),nn.LayerNorm(128),nn.GELU())
        self.command=nn.Linear(7,128)
        self.local=nn.Linear(128,128)
        self.enrich=nn.Linear(128,V,bias=False)
        self.read=nn.Linear(V,96)
        self.direct=nn.Sequential(nn.Linear(3*96,64),nn.GELU(),nn.Linear(64,1))
        self.register_buffer('threshold',torch.tensor(.65))

    def contextual(self,mixed,memory,plan,phase):
        context=self.plan(plan.flatten(1))[:,None]
        cmd=plan[:,phase.clamp_max(HIGH-1)]
        return mixed+self.enrich(torch.tanh(self.local(memory)+context+self.command(cmd)))

    def scores(self,a,b,c):
        first=b-a;second=c-b
        if self.kind=='geometry':
            v1=F.normalize(first,dim=-1,eps=1e-6);v2=F.normalize(second,dim=-1,eps=1e-6)
            dynamic=(first.norm(dim=-1)>1e-6)&(second.norm(dim=-1)>1e-6)
            g=torch.where(dynamic,(v1-v2).norm(dim=-1)/2,0.)
            return (g-self.threshold)/.07
        return self.direct(torch.cat([self.read(c),self.read(first),self.read(second)],-1)).squeeze(-1)-2.

    def forward(self,z,h,plan):
        phase=torch.arange(TOTAL,device=z.device)
        path=self.contextual(z,h,plan,phase)
        return self.scores(path[:,LOW-2:HIGH-2],path[:,LOW-1:HIGH-1],path[:,LOW:HIGH])

def frozen_motor(root,seed,parent='fixed'):
    state=torch.load(root/'models'/f'full_{parent}_{seed}.pt',map_location='cuda',weights_only=True)
    stats={k:state[k] for k in ('zm','zs','qm','qs','am','ast')}
    net=Policy(stats,512).cuda().eval();net.load_state_dict(state)
    return net.requires_grad_(False)

@torch.no_grad()
def alternatives(net,batch):
    z,q,p,lang,act=batch
    u=(z-net.zm)/net.zs;goal=net.lang(lang)[:,None].expand(-1,u.size(1),-1)
    h=net.memory(torch.cat([net.visual(u),(q-net.qm)/net.qs,p,goal],-1))[0][:,HISTORY:]
    mixed=u[:,HISTORY:]+net.enrich(h)
    proposals=net.decode(mixed).reshape(-1,TOTAL,HIGH,7)
    paths=net.trajectories(proposals,h,net.cuts)
    ref=(act-net.am)/net.ast
    risk=(paths-ref[:,None]).abs().mean((-2,-1))
    return mixed,h,proposals[:,0],risk

def distribution(logit):
    cont=F.logsigmoid(-logit);before=F.pad(cont.cumsum(-1),(1,0),value=0)
    mass=(before+F.pad(F.logsigmoid(logit),(0,1),value=0)).exp()
    return mass,(cont.cumsum(-1)>np.log(.5)).sum(-1)

@torch.no_grad()
def score_data(ds,net,gate,idx):
    p=[];r=[];decisions=[]
    for pos in range(0,len(idx),48):
        z,h,tok,cost=alternatives(net,ds.batch(idx[pos:pos+48]))
        logits=gate(z,h,tok);mass,cut=distribution(logits)
        r.append(cost.cpu().numpy());decisions.append((LOW+cut).cpu().numpy())
        p.append(cost.gather(1,cut[:,None])[:,0].cpu().numpy())
    return np.concatenate(p),np.concatenate(decisions),np.concatenate(r)

def fit(ds,root,seed,kind,parent='fixed'):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=frozen_motor(root,seed,parent);gate=ActivePlan(kind).cuda()
    source=ds.records('train','full');val=ds.window(ds.records('validation','full'))
    test=ds.window(ds.records('unseen','full'),windows=4)
    # Calibrate the fixed turn readout against an unlabeled source sample.
    with torch.no_grad():
        if kind=='geometry':
            idx=ds.window(source[::5]);ang=[]
            for start in range(0,len(idx),48):
                z,h,t,_=alternatives(net,ds.batch(idx[start:start+48]))
                ang.append(gate(z,h,t).flatten()*.07+gate.threshold)
            gate.threshold.copy_(torch.quantile(torch.cat(ang),.85))
    opt=torch.optim.AdamW(gate.parameters(),lr=.00075,weight_decay=.008)
    out=root/('conditioned' if parent=='fixed' else 'coverage_readers');out.mkdir(exist_ok=True);base=out/f'{kind}_{seed}';trace=[];best=np.inf
    for step in range(1501):
        if step%250==0:
            err=score_data(ds,net,gate,val)[0].mean();trace.append([step,float(err)])
            if err<best:
                best=err;chosen=step;torch.save(gate.state_dict(),base.with_suffix('.pt'))
        if step==1500:break
        picked=[source[i] for i in rng.integers(len(source),size=32)]
        z,h,tok,cost=alternatives(net,ds.batch(ds.window(picked,rng)))
        logits=gate(z,h,tok);prob,cut=distribution(logits)
        cost_range=cost.std(1,keepdim=True).clamp_min(.01)
        centered=(cost-cost.mean(1,keepdim=True))/cost_range
        risk=(prob*centered).sum(1).mean()
        later=(torch.arange(12,device='cuda')+3).clamp_max(12)
        gain=(cost[:,later]-cost[:,:-1])/cost_range
        # Log-odds offset is common to both comparators; no prespecified turn labels.
        local=F.smooth_l1_loss(logits+2.,gain.clamp(-3,3))
        opt.zero_grad();(risk+.15*local).backward();nn.utils.clip_grad_norm_(gate.parameters(),2.);opt.step()
    gate.load_state_dict(torch.load(base.with_suffix('.pt'),weights_only=True))
    err,cut,cost=score_data(ds,net,gate,test)
    np.savez_compressed(base.with_suffix('.npz'),error=err,cut=cut,cost=cost,index=test)
    base.with_suffix('.json').write_text(json.dumps(dict(seed=seed,kind=kind,best=chosen,validation=trace,
        selected=float(best),source_motor_sha=digest(root/'models'/f'full_{parent}_{seed}.pt'),reader_sha=digest(base.with_suffix('.pt'))),indent=2))
    print(kind,seed,'test',err.mean(),'fixed',cost[:,12-LOW].mean(),'oracle',cost.min(1).mean(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--assets',type=Path,default=Path('/workspace/aktok'))
    p=ap.parse_args();torch.set_num_threads(1);ds=Episodes(p.assets)
    for seed in SEEDS:
        for kind in ('direct','geometry'):
            if not (p.root/'conditioned'/f'{kind}_{seed}.json').exists():fit(ds,p.root,seed,kind)
