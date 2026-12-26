"""Paired timing ablation with the destination actually used by the frozen feedback decoder."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_train import setup
from dense_model import probabilities,choose
from cost_curve import reference_histories,observed,curves
from train import read_episodes

MODES=('scalar','signed','direct')
SEEDS=(11,22,33)


@torch.inference_mode()
def extract(base,planner,decoder,norm,action,rows):
    contexts=[];goals=[];outcomes=[];ids=[];tasks=[]
    for begin in range(0,len(rows),8):
        episodes=read_episodes(action/'cache',rows[begin:begin+8],min_length=20)
        if not episodes:continue
        reference_histories(episodes,base,planner)
        zs,qs,acts,hs=observed(base,episodes)
        candidates=[(j,t) for j,e in enumerate(episodes) for t in range(0,len(e['a'])-19,20)]
        for start in range(0,len(candidates),24):
            sample=candidates[start:start+24]
            selected=[episodes[i] for i,t in sample];offset=[t for _,t in sample]
            h=torch.stack([hs[i,t:t+20] for i,t in sample])
            x=torch.stack([torch.cat((zs[i,t:t+20],qs[i,t:t+20],F.pad(episodes[i]['a'][:-1],(0,0,1,0))[t:t+20]),-1) for i,t in sample])
            g=torch.stack([zs[i,t]+episodes[i]['memory'][t//10,256:] for i,t in sample])
            c=curves(base,planner,decoder,selected,offset,h,norm,common=False)
            contexts.append(x[:,:15].half().cpu());goals.append(g.half().cpu());outcomes.append(c.cpu())
            ids.extend([(e['id'],t) for e,t in zip(selected,offset)])
            tasks.extend([e['task'] for e in selected])
    return torch.cat(contexts),torch.cat(goals),torch.cat(outcomes),np.array(tasks),np.array(ids)


class Router(nn.Module):
    def __init__(self,mode,goal):
        super().__init__();self.mode=mode;self.goal=goal
        self.inputs=nn.Linear(271,64);self.dest=nn.Linear(256,64,bias=False)
        self.gru=nn.GRU(64,64,batch_first=True);self.enrich=nn.Linear(64,48)
        self.direction=nn.Linear(48,1);self.size_scale=nn.Parameter(torch.tensor(2.0))
        self.age=nn.Parameter(torch.zeros(10))
    def forward(self,x,g):
        a=self.inputs(x)+(self.dest(g)[:,None] if self.goal else 0)
        h=self.enrich(self.gru(a.tanh())[0]).tanh()
        t=torch.arange(5,15,device=x.device)
        if self.mode=='direct':
            v=self.direction(h[:,t]).squeeze(-1)
        else:
            val=[]
            for k in (2,4):
                u=F.normalize(h[:,t-k]-h[:,(t-2*k).clamp_min(0)],dim=-1)
                w=F.normalize(h[:,t]-h[:,t-k],dim=-1)
                if self.mode=='signed':val.append(self.direction(F.normalize(w-u,dim=-1)).squeeze(-1))
                else:val.append(self.size_scale*(1-(u*w).sum(-1)))
            v=torch.stack(val).mean(0)
        return v+self.age-(15-t).log()


def prep(row,stats):
    x,g,c,task,ids=row
    mu,sd,gm,gs=stats
    return ((x.float()-mu)/sd).clamp(-6,6).cuda(),((g.float()-gm)/gs).clamp(-6,6).cuda(),c.cuda(),task,ids


def val_loss(y,cut,task):
    err=y[np.arange(len(y)),cut]
    return np.mean([err[task==v].mean() for v in np.unique(task)])


def fit(src,val,stats,out):
    x,g,c,_,_=src;vx,vg,vc,tasks,_=val
    for mode in MODES:
        for use_goal in (False,True):
            votes=[];saved=[]
            for seed in SEEDS:
                torch.manual_seed(seed);rng=np.random.default_rng(seed)
                model=Router(mode,use_goal).cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
                for _ in range(350):
                    i=rng.integers(len(x),size=64)
                    logit=model(x[i],g[i]);center=c[i]-c[i].mean(1,keepdim=True)
                    loss=(probabilities(logit)*center).sum(1).mean()*100+.005*logit.square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                with torch.no_grad():votes.append(model(vx,vg).cpu())
                saved.append({k:v.detach().cpu() for k,v in model.state_dict().items()})
            avg=torch.stack(votes).mean(0);target=vc.cpu().numpy()
            th=min(np.linspace(-3,3,61),key=lambda th:(val_loss(target,(choose(avg,float(th))-5).numpy(),tasks),abs(th)))
            torch.save(dict(weights=saved,threshold=float(th),stats=stats,mode=mode,goal=use_goal),out/f'{mode}_{int(use_goal)}.pt')


@torch.inference_mode()
def score(row,out):
    x,g,c,tasks,ids=row;cost=c.cpu().numpy();hist={}
    for mode in MODES:
        for goal in (0,1):
            name=f'{mode}_{goal}';ck=torch.load(out/(name+'.pt'),weights_only=True)
            for donation in (False,True) if goal else (False,):
                ii=np.arange(len(g))
                if donation:
                    for t in np.unique(tasks):
                        ix=np.flatnonzero(tasks==t)
                        # Rotate complete episode groups for this sensitivity analysis.
                        unique=np.unique(ids[ix,0])
                        for j,e in enumerate(unique):
                            a=ix[ids[ix,0]==e];b=ix[ids[ix,0]==unique[(j+1)%len(unique)]]
                            ii[a]=b[np.arange(len(a))%len(b)]
                models=[]
                for w in ck['weights']:
                    net=Router(mode,goal).cuda().eval();net.load_state_dict(w)
                    models.append(torch.cat([net(x[s:s+256],g[ii[s:s+256]]).cpu() for s in range(0,len(x),256)]))
                cut=(choose(torch.stack(models).mean(0),ck['threshold'])-5).numpy()
                hist[name+('_donor' if donation else '')]=cut
    hist['fixed10']=np.full(len(x),5);hist['oracle']=cost.argmin(1)
    result={}
    for name,cut in hist.items():
        per={str(t):float(cost[tasks==t][np.arange((tasks==t).sum()),cut[tasks==t]].mean()) for t in np.unique(tasks)}
        result[name]=dict(task_macro=np.mean(list(per.values())),per_task=per,mean_duration=float((cut+5).mean()))
    for ctrl in ('fixed10','signed_0','scalar_1','direct_1','signed_1_donor'):
        delta=np.array(list(result['signed_1']['per_task'].values()))-np.array(list(result[ctrl]['per_task'].values()))
        bs=np.random.default_rng(2712).choice(delta,(10000,len(delta))).mean(1)
        result['signed_1'].setdefault('paired_cost_difference',{})[ctrl]=[float(delta.mean()),*np.quantile(bs,[.025,.975]).tolist()]
    np.savez_compressed(out/'decisions.npz',ids=ids,task=tasks,cost=cost,**hist)
    return result


def main(action,out):
    torch.set_num_threads(1);out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((action/'cache/manifest.json').read_text())['splits']
    roots=setup(action)
    def get(split,cap):
        rows=meta[split]
        selected=[r for t in sorted({r['task'] for r in rows}) for r in sorted([r for r in rows if r['task']==t],key=lambda r:r['id'])[:cap]]
        return extract(*roots,action,selected)
    tr=get('train',12);va=get('validation',4)
    stats=(tr[0].float().mean((0,1)),tr[0].float().std((0,1)).clamp_min(.01),tr[1].float().mean(0),tr[1].float().std(0).clamp_min(.01))
    fit(prep(tr,stats),prep(va,stats),stats,out)
    from hashlib import sha256
    (out/'lock.json').write_text(json.dumps({f.name:sha256(f.read_bytes()).hexdigest() for f in out.glob('*.pt')},indent=2))
    te=get('unseen',10000);report=score(prep(te,stats),out)
    record=dict(windows=[len(r[0]) for r in (tr,va,te)],episodes=[len(np.unique(r[4][:,0])) for r in (tr,va,te)],arms=report)
    (out/'report.json').write_text(json.dumps(record,indent=2))
    print(record['windows'],{k:round(v['task_macro'],5) for k,v in report.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.action,a.out)
