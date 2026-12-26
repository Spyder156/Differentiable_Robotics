"""Learn stopping decisions from all possible replacement times of the actual trained motor."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from train_actor import ROOT,Bank,language,digest,atomic
from policy import Actor,H,K
from clock import Clock,probabilities,decisions


@torch.inference_mode()
def cache(root,rep,seed,split,net,rows,lang):
    path=root/'table'/f'{rep}_{seed}_{split}.pt'
    if path.is_file():return torch.load(path,weights_only=True)
    b=Bank(root,rows,rep);codes=[];plans=[]
    for ix in torch.arange(b.n,device='cuda').split(384):
        v,q,p,task,a,fq,valid=b.index(ix)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            code=net.observe(v,q,p,lang[task]);y,_,_=net.plan(code)
        codes.append(code[:,-1].half());plans.append(y.half())
    code=torch.cat(codes);pred=torch.cat(plans)
    # Score every possible 2-of-20 placement against real subsequent expert actions.
    offsets=torch.arange(K,device='cuda');starts=torch.cat([torch.arange(i,i+n-19,4,device='cuda') for i,n in b.ranges if n>=20]);records=[]
    for ix in starts.split(512):
        ids=ix[:,None]+offsets;truth=(b.d['a'][ids]-net.am)/net.astd
        costs=[]
        for t in range(6,15):
            seq=torch.cat([pred[ix,:t],pred[ix+t,:20-t]],1).float()
            costs.append((seq-truth).abs().mean((1,2)))
        records.append(torch.stack(costs,1))
    # Saved once per split. Both learners see exactly the same coded observations and costs.
    data=dict(obs=code.cpu(),starts=starts.cpu(),cost=torch.cat(records).cpu(),task=b.d['task'][starts].cpu())
    tmp=path.with_suffix('.part');torch.save(data,tmp);tmp.replace(path);return data


def train(root,rep,seed):
    torch.set_float32_matmul_precision('high');lf=root/'models'/f'{rep}_{seed}.pt';receipt=json.loads(lf.with_suffix('.json').read_text())
    if digest(lf)!=receipt['weight']:raise ValueError('Actor freeze changed')
    net=Actor().cuda().eval();net.load_state_dict(torch.load(lf,weights_only=True));lang=language(root)
    splits=json.loads((root/'data/design.json').read_text())['splits']
    tables={name:{k:v.cuda() for k,v in cache(root,rep,seed,name,net,splits[name],lang).items()} for name in ('train','validation','unseen')}
    off=torch.arange(20,device='cuda')
    def batch(table,idx):
        return table['obs'][table['starts'][idx,None]+off].float(),table['cost'][idx]
    def held(model,name):
        d=tables[name];scores=[]
        with torch.no_grad():
            for ix in torch.arange(len(d['starts']),device='cuda').split(256):
                obs,_=batch(d,ix);scores.append(model(obs))
        return torch.cat(scores)
    for kind in ('signed','direct'):
        out=root/'routers'/f'{rep}_{seed}_{kind}.pt'
        if out.with_suffix('.json').exists():continue
        torch.manual_seed(seed);model=Clock(kind).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0003)
        gen=torch.Generator(device='cuda').manual_seed(seed+330);best=float('inf');tracking={}
        for step in range(1,2501):
            d=tables['train'];ix=torch.randint(len(d['starts']),(192,),device='cuda',generator=gen);obs,cost=batch(d,ix)
            regret=cost-cost.min(1,keepdim=True).values
            # Scale per block to avoid a handful of high-motion examples dominating timing.
            scaled=regret/cost.std(1,keepdim=True).clamp_min(.012)
            p=probabilities(model(obs));obj=(p*scaled).sum(1).mean()-.035*(p*torch.log(p.clamp_min(1e-8))).sum(1).neg().mean()
            opt.zero_grad(set_to_none=True);obj.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if step in (500,1250,2500):
                z=held(model,'validation');c=tables['validation']['cost'];i=torch.arange(len(z),device='cuda')
                options=[(float(c[i,decisions(z,t)].mean()),t) for t in np.arange(-3,3.01,.25)]
                val,thr=min(options);tracking[step]=val
                if val<best:
                    best=val;selected=step;th=thr;tmp=out.with_suffix('.part');torch.save(dict(weights=model.state_dict(),threshold=float(th)),tmp);tmp.replace(out)
        model.load_state_dict(torch.load(out,weights_only=True)['weights'])
        offline={}
        for name in ('validation','unseen'):
            z=held(model,name);c=tables[name]['cost'];i=torch.arange(len(z),device='cuda');at=decisions(z,th)
            offline[name]={'count':len(z),'fixed':float(c[:,4].mean()),'learned':float(c[i,at].mean()),'oracle':float(c.min(1).values.mean()),'phase_histogram':torch.bincount(at,minlength=9).tolist()}
        atomic(out.with_suffix('.json'),dict(clock=kind,actor_sha256=digest(lf),weights=digest(out),threshold=th,validation=tracking,chosen=selected,offline=offline))
        print(rep,seed,kind,offline,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rep');p.add_argument('seed',type=int);a=p.parse_args();train(ROOT,a.rep,a.seed)
