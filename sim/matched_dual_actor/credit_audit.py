"""Isolate boundary credit and compare timing to within-task, within-phase schedule transplants."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import ActorPolicy, FIRST, LAST, HISTORY, HORIZON
from train import Demos, write, sha


def path_costs(m,b,idx):
    history,target=b.batch(idx)
    h=m.encode(*history)
    split=b.offsets[1:]
    positions=b.horizon
    pred=m.forecasts(h[:,b.offsets+HISTORY-1])
    target_n=m.norm('a',target)
    err=F.smooth_l1_loss(pred[...,:6],target_n[...,:6],reduction='none',beta=.2).mean(-1)
    err=err+.35*F.binary_cross_entropy_with_logits(pred[...,6],(target[...,6]>0).float(),reduction='none')
    costs=((err[:,:1]*(positions[None]<split[:,None])).sum(-1)+
           (err[:,1:]*(positions[None]<(HORIZON-split[:,None]))).sum(-1))/HORIZON
    stages=split[None].expand(len(idx),-1)
    logits=m.logit(h,stages+HISTORY-1,stages,m.native(pred[:,0]).detach())[:,:-1]
    p=logits.sigmoid()
    S=torch.cat((torch.ones_like(p[:,:1]),(1-p).cumprod(1)),1)
    weights=torch.cat((p,torch.ones_like(p[:,:1])),1)*S
    hard=torch.cat((logits>0,torch.ones_like(p[:,:1],dtype=torch.bool)),1).int().argmax(1)
    if m.mode=='fixed':hard.fill_(10-FIRST)
    assert torch.allclose(weights.sum(1),torch.ones(len(idx),device=idx.device),atol=1e-5)
    return costs, logits, weights, hard


def credit(m,b):
    if m.mode=='fixed':return {'routing':'constant, no gradient used'}
    m.zero_grad(set_to_none=True)
    idx=b.draw('train',64,torch.Generator(device='cuda').manual_seed(9492))
    c,z,w,_=path_costs(m,b,idx)
    # This exact derivative holds all counterfactual motor error targets constant.
    loss=(w*c.detach()).sum(1).mean()
    params=dict(m.named_parameters())
    gs=torch.autograd.grad(loss,[z,*params.values()],allow_unused=True)
    sums=defaultdict(float)
    for (name,p),g in zip(params.items(),gs[1:]):
        if name.startswith('visual.0.'):group='exterior_projection'
        elif name.startswith('visual.1.'):group='wrist_projection'
        else:group=name.split('.')[0]
        sums[group]+=0. if g is None else float(g.square().sum())
    assert sums['exterior_projection']>0 and sums['wrist_projection']>0 and sums['qkv']>0 and sums['path']>0
    assert sums['motor']==0
    g=gs[0]
    j=int(g.abs().reshape(-1).argmax());delta=torch.zeros_like(z).reshape(-1);delta[j]=.001
    def scalar(zz):
        p=zz.double().sigmoid();sur=torch.cat((torch.ones_like(p[:,:1]),(1-p).cumprod(1)),1)
        return (torch.cat((p,torch.ones_like(p[:,:1])),1)*sur*c.detach().double()).sum(1).mean()
    diff=float((scalar(z.detach()+delta.reshape_as(z))-scalar(z.detach()-delta.reshape_as(z)))/.002)
    return dict(expected_imitation_charge=float(loss.detach()),max_abs_logit_derivative=float(g.abs().max()),
         automatic_at_selected=float(g.flatten()[j]),central_difference_at_selected=diff,
         derivative_l2={k:v**.5 for k,v in sums.items()},source_windows=64)


@torch.inference_mode()
def collect(m,b,split):
    valid=b.eligible[split]
    idx=valid[(valid-b.low[valid])%20==0]
    cmp=[];dec=[]
    for i in idx.split(64):
        cs,_,_,hard=path_costs(m,b,i);cmp.append(cs.cpu().numpy());dec.extend(hard.cpu().tolist())
    ids=idx.cpu().numpy()
    return (np.concatenate(cmp),np.array(dec),b.tasks[idx].cpu().numpy(),
       ((idx-b.low[idx])//20).cpu().numpy(),b.low[idx].cpu().numpy(),ids)


def compare(train,val):
    C,S,T,P,E,_=val
    a,b,t,p,e,_=train
    n=len(S)
    counter={k:np.empty(n) for k in ('policy','fixed10','source_task_phase','matched_schedule','all_split_hindsight')}
    matched=np.zeros(n,dtype=bool)
    for i in range(n):
        key=(t==T[i])&(p==P[i])
        if not key.any():key=t==T[i]
        assert key.any()
        # Break exact ties by closeness to ten.
        src=a[key].mean(0);k=min(range(11),key=lambda j:(src[j],abs(j-5),j))
        srcd=(T==T[i])&(P==P[i])&(E!=E[i])
        matched[i]=srcd.any()
        counter['policy'][i]=C[i,S[i]];counter['fixed10'][i]=C[i,5]
        counter['source_task_phase'][i]=C[i,k];counter['all_split_hindsight'][i]=C[i].min()
        counter['matched_schedule'][i]=np.mean(C[i,S[srcd]]) if matched[i] else C[i,S[i]]
    rng=np.random.default_rng(6913)
    result={}
    for name,v in counter.items():
        eligible=matched if name=='matched_schedule' else np.ones(n,dtype=bool)
        d=counter['policy']-v
        by=np.array([d[(T==t)&eligible].mean() for t in np.unique(T[eligible])])
        bs=by[rng.integers(len(by),size=(4000,len(by)))].mean(1)
        result[name]=dict(eligible=int(eligible.sum()),units='normalized 20-command imitation cost',
            baseline_mean=float(v[eligible].mean()),own_mean=float(counter['policy'][eligible].mean()),
            own_minus_baseline_macro_task=float(by.mean()),task_bootstrap_95=np.quantile(bs,[.025,.975]).tolist())
    return result


def main(root):
    b=Demos(root/'data')
    out=root/'credit_audit';out.mkdir(exist_ok=True)
    for p in sorted((root/'models').glob('*.json')):
        dest=out/p.name
        if dest.exists():continue
        m=ActorPolicy.load(p.with_suffix('.pt')).model
        report=credit(m,b)
        train=collect(m,b,'train');val=collect(m,b,'validation')
        C,S,T,P,E,ids=val
        archive=dest.with_suffix('.npz');np.savez_compressed(archive,cost=C,split=S+FIRST,task=T,block=P,episode_start=E,frame=ids)
        write(dest,dict(weights=sha(p.with_suffix('.pt')),source_frames=len(train[1]),validation_frames=len(S),
             report=compare(train,val),gradient=report,arrays_sha256=sha(archive)))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);args=a.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');main(args.root)
