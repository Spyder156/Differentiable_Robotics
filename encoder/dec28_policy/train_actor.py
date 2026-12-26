"""Train three-seed matched actors on complete disjoint episodes and immutable visual cells."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from policy import Actor,H,K

ROOT=Path('/workspace/aktok/dec28_policy')
SEEDS=(11,22,33)
REPRS=('dino','predictive','straight')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(path,data):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def language(root):
    with np.load(root/'data/text_clip.npz') as f:
        v=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        return torch.tensor(v,dtype=torch.float32,device='cuda')


class Bank:
    def __init__(self,root,rows,variant):
        lazy=variant!='dino' and os.environ.get('AKTOK_STREAM_VISUAL')=='1'
        arrays={k:[] for k in ('v','q','a','begin','end','task')};self.ranges=[];offset=0
        for row in rows:
            with np.load(root/'data/episodes'/row['file']) as f:
                if variant=='dino' or lazy:v=f['raw']
                else:
                    with np.load(root/'data'/variant/row['file']) as proxy:v=proxy['v']
                q=f['q'];a=f['a'];n=len(q)
                if v.shape!=(n,17,32) or a.shape!=(n,7) or q.shape!=(n,8):raise ValueError('Cell/action alignment')
                for k,x in zip(arrays,(v.astype('float16'),q.astype('float32'),a.astype('float32'),np.full(n,offset),np.full(n,offset+n-1),np.full(n,row['task']))):arrays[k].append(x)
                self.ranges.append((offset,n));offset+=n
        self.d={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in arrays.items()};self.n=offset
        if lazy:
            from straight_runtime import VisualStream
            enc=VisualStream(root/'encoders'/(variant+'.pt'),root/'data/projections.npz','cuda')
            with torch.inference_mode():
                cells=self.d['v']
                for ix in range(0,len(cells),128):
                    cells[ix:ix+128].copy_(enc.from_cells(cells[ix:ix+128]).half())

    def index(self,t):
        d=self.d;b=d['begin'][t,None]
        hist=torch.maximum(t[:,None]+torch.arange(1-H,1,device=t.device),b)
        steps=t[:,None]+torch.arange(K,device=t.device);valid=steps<=d['end'][t,None];steps=steps.minimum(d['end'][t,None])
        prev=d['a'][(hist-1).clamp_min(0)]*(hist>b)[:,:,None]
        return d['v'][hist].float(),d['q'][hist],prev,d['task'][t],d['a'][steps],d['q'][steps],valid


def loss(net,bank,t,lang,train):
    v,q,p,task,a,fq,valid=bank.index(t);target=(a-net.am)/net.astd
    with torch.autocast('cuda',dtype=torch.bfloat16):
        obs=net.observe(v,q,p,lang[task]);pred,pose,kl=net.plan(obs,target if train else None,valid)
    err=(pred.float()-target).abs().mean(-1)
    forward=(pose.float()-(fq-q[:,-1:])/net.qs).abs().mean(-1)
    return ((err+.12*forward)*valid).sum()/valid.sum()+.025*kl,err.mul(valid).sum()/valid.sum()


def score(net,bank,lang):
    net.eval();total=0.;count=0
    with torch.no_grad():
        for t in torch.arange(0,bank.n,31,device='cuda').split(96):
            _,v=loss(net,bank,t,lang,False);total+=len(t)*float(v);count+=len(t)
    return total/count


def fit(root,variant,seed,steps=18000):
    models=root/'models';tag=f'{variant}_{seed}';receipt=models/(tag+'.json')
    if receipt.exists():return
    torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
    spec=json.loads((root/'data/design.json').read_text())['splits'];lang=language(root)
    # Source hold-out expert windows never affect checkpoint selection.
    train=Bank(root,spec['train'],variant);val=Bank(root,spec['validation'],variant)
    net=Actor().cuda()
    for k,sm,ss in [('q','qm','qs'),('a','am','astd')]:
        getattr(net,sm).copy_(train.d[k].mean(0));getattr(net,ss).copy_(train.d[k].std(0).clamp_min(.005))
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0003)
    rng=torch.Generator(device='cuda').manual_seed(seed+383);scores={};best=float('inf');weight=models/(tag+'.pt')
    for step in range(1,steps+1):
        if step==12001:
            for group in opt.param_groups:group['lr']=.00018
        net.train();t=torch.randint(train.n,(80,),generator=rng,device='cuda')
        obj,_=loss(net,train,t,lang,True);opt.zero_grad(set_to_none=True);obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step%500==0:print(tag,step,float(obj.detach()),flush=True)
        if step%4500==0 or step==steps:
            v=score(net,val,lang);scores[step]=v
            if v<best:
                best=v;winner=step;temp=weight.with_suffix('.part');torch.save(net.state_dict(),temp);temp.replace(weight)
    net.load_state_dict(torch.load(weight,weights_only=True));del train,val
    test=Bank(root,spec['unseen'],variant)
    atomic(receipt,dict(variant=variant,seed=seed,weight=digest(weight),actor_source=digest(Path(__file__).with_name('policy.py')),data=digest(root/'data/design.json'),params=sum(p.numel() for p in net.parameters()),validation=scores,chosen=winner,unseen_l1=score(net,test,lang),examples=steps*80,steps=steps))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--variant',choices=REPRS,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--steps',type=int,default=18000);a=p.parse_args();fit(a.root,a.variant,a.seed,a.steps)
