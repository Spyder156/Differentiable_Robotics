"""Paired action-only fits and exact expectation over a causal two-call schedule."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from model import IntentMotor,D,FIRST,LAST,HORIZON

R=Path('/workspace/intention_study')
BUDGETS=(300,1800,5400)
SEEDS=(11,22,33)
BATCH=48
WARM=8

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(p,x):
    t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)

class Bank:
    def __init__(self):
        design=json.loads((R/'inputs/design.json').read_text())['splits']
        fields={k:[] for k in ('h','shift','a')}
        self.ids={};self.meta=[];self.task=[];self.eids=[]
        total=0
        for split in ('train','validation'):
            use=[]
            for r in design[split]:
                with np.load(R/'features'/f"ep{r['id']}.npz") as z:
                    n=len(z['a'])
                    for k in fields:fields[k].append(z[k])
                for start in range(0,n-HORIZON+1,HORIZON):
                    self.meta.append([total+start,total]);use.append(len(self.meta)-1)
                    self.task.append(r['task']);self.eids.append(r['id'])
                total+=n
            self.ids[split]=np.array(use,dtype='int64')
        self.h,self.shift,self.a=(torch.as_tensor(np.concatenate(fields[k]),device='cuda') for k in fields)
        self.meta=torch.tensor(self.meta,device='cuda')
        self.task=np.array(self.task)
        self.eids=np.array(self.eids)

    def batch(self,ids):
        idx,lo=self.meta[ids].unbind(-1)
        t=torch.maximum(lo[:,None],idx[:,None]+torch.arange(-WARM,HORIZON,device='cuda'))
        return self.h[t],self.shift[t],self.a[t[:,WARM:]]

def predictions(m,raw):
    full=m.mix(raw)
    h=full[:,WARM:];b=len(h);dev=h.device
    starts=torch.tensor([0,*range(FIRST,LAST+1)],device=dev);ticks=torch.arange(HORIZON,device=dev)
    stages=ticks[None]-starts[:,None]
    age=stages.clamp(0,HORIZON-1)
    # A separate token for each candidate start; all issue only from their own observed prefix.
    tok,proposals=m.open(h[:,starts]);expanded=tok[:,:,None,:]
    q=proposals.gather(2,age[None,:,:,None].expand(b,-1,-1,7))
    live=m.correction(expanded,h[:,None],age)-m.correction(expanded,expanded,age)
    z0=tok[:,0]
    cand=torch.arange(FIRST,LAST,device=dev)
    triple=h[:,cand[:,None]+torch.tensor([-4,-2,0],device=dev)]
    logit=m.energy(triple,z0[:,None].expand(-1,len(cand),-1))
    return q,q+live,logit,h,tok,proposals

def per_tick(m,p,a):
    target=m.parent.norm('a',a)[:,None]
    arm=F.smooth_l1_loss(p[...,:6],target[...,:6].expand_as(p[...,:6]),reduction='none',beta=.2).mean(-1)
    jaw=F.binary_cross_entropy_with_logits(p[...,6],(a[:,None,:,6]>0).float().expand_as(p[...,6]),reduction='none')
    return arm+.35*jaw

def segments(error,weight='frame'):
    cut=torch.arange(FIRST,LAST+1,device=error.device)[:,None]
    before=torch.arange(HORIZON,device=error.device)[None]<cut
    a=(error[:,0,None]*before).sum(-1);b=(error[:,1:]*(~before)).sum(-1)
    if weight=='frame':return (a+b)/HORIZON
    if weight=='chunk':return .5*(a/cut.T+b/(HORIZON-cut.T))
    raise ValueError(weight)

def stop_probs(logits):
    p=(logits/.8).sigmoid()
    ones=torch.ones_like(p[:,:1])
    survival=torch.cat((ones,(1-p).cumprod(1)),1)
    return survival*torch.cat((p,ones),1)

def chosen(logit,threshold):
    stop=logit>threshold
    return torch.cat((stop,torch.ones_like(stop[:,:1])),1).to(torch.int64).argmax(1)

def pick(values,cut):
    return values.gather(1,cut[:,None]).squeeze(1)

@torch.no_grad()
def get_cuts(m,bank,split,threshold=None):
    ids=bank.ids[split];ls=[]
    for begin in range(0,len(ids),128):
        raw,_,_=bank.batch(ids[begin:begin+128])
        ls.append(predictions(m,raw)[2])
    logits=torch.cat(ls);thr=threshold
    if thr is None:
        # Fixed choice independent of task outcomes. Find validation threshold whose mean split is closest to ten.
        for_lim=torch.quantile(logits.flatten(),torch.linspace(.01,.995,151,device='cuda'))
        err=[abs(float(chosen(logits,v).float().mean()+FIRST)-10) for v in for_lim]
        thr=float(for_lim[int(np.argmin(err))])
    return chosen(logits,thr).cpu().numpy(),thr

def perturbation_context(m,clean,shift):
    v=m.mix(clean)[:,WARM:];w=m.mix(shift)[:,WARM:]
    return F.smooth_l1_loss(v,w,beta=.2)

@torch.no_grad()
def evaluate(m,bank,pinned=None):
    rows=[]
    if pinned is None:
        hard,thr=get_cuts(m,bank,'validation');m.threshold.fill_(thr)
    else:
        hard=pinned[bank.ids['validation']];thr=float(m.threshold)
    modes=('fixed','pinned') if pinned is not None else ('fixed','geometry')
    for start in range(0,len(hard),100):
        ix=bank.ids['validation'][start:start+100]
        h,shift,a=bank.batch(ix);ycmd,yint,lg,mixed,_,_=predictions(m,h)
        _,_,_,jitter,_,_=predictions(m,shift)
        values={}
        for k,y in [('command',ycmd),('intention',yint)]:
            native=m.native(y);error=(native[...,:6]-a[:,None,:,:6]).abs().mean(-1)
            wrong=((native[...,6]>0)!=(a[:,None,:,6]>0)).float()
            for schedule in modes:
                if schedule=='fixed':c=np.full(len(ix),10-FIRST)
                elif schedule=='geometry':c=hard[start:start+len(ix)]
                else:c=pinned[ix]
                cut=torch.as_tensor(c,device='cuda')
                for metric,field in [('arm_mae',error),('jaw_error',wrong)]:
                    values[k+'_'+schedule+'_'+metric]=pick(segments(field),cut).cpu().numpy()
        values['jitter_shift_rms']=(mixed-jitter).square().mean((1,2)).sqrt().cpu().numpy()
        values['physical_tick_rms']=(mixed[:,1:]-mixed[:,:-1]).square().mean((1,2)).sqrt().cpu().numpy()
        values['actual_split']=hard[start:start+len(ix)]+FIRST
        rows.append(values)
    summary={k:float(np.concatenate([v[k] for v in rows]).mean()) for k in rows[0]}
    summary['threshold']=thr;summary['n_blocks']=len(hard)
    summary['per_instruction']={str(t):{k:float(np.concatenate([v[k] for v in rows])[bank.task[bank.ids['validation']]==t].mean()) for k in rows[0]} for t in np.unique(bank.task[bank.ids['validation']])}
    return summary

def make(seed):
    torch.manual_seed(seed)
    m=IntentMotor.from_parent(R/'inputs/fixed_11_9600.pt').cuda().train()
    original=[p for p in m.parent.motor.parameters()];existing={id(p)for p in original}
    new=[p for p in m.parameters() if p.requires_grad and id(p) not in existing]
    opt=torch.optim.AdamW([{'params':new,'lr':.00030},{'params':original,'lr':.00010}],weight_decay=.001)
    return m,opt

def save(m,bank,seed,step,branch,prior,draw,audit,elapsed,trace,pinned):
    val=evaluate(m,bank,pinned)
    core=f'{seed}_{step}';root=R/'models' if branch=='primary' else R/'weighting'/branch
    root.mkdir(parents=True,exist_ok=True)
    main=root/f'intention_{core}.pt';tmp=main.with_suffix('.part')
    torch.save(dict(state=m.state_dict(),kind='intention',seed=seed,updates=step,design=branch,threshold=float(m.threshold)),tmp);tmp.replace(main)
    # Both roles read the same shared tensors; loading with kind='command' selects queued execution.
    cmd=root/f'command_{core}.pt'
    import os
    if not cmd.exists():os.link(main,cmd)
    info=dict(seed=seed,step=step,branch=branch,weights=sha(main),sha256=sha(main),parent=prior,source=sha(R/'inputs/design.json'),
              draw_sha256=draw.hexdigest(),actual_updates=step,batch=BATCH,train_blocks=len(bank.ids['train']),
              validation=val,gradients=audit,seconds=elapsed,trace=trace,joint_kind_override=True)
    if pinned is not None:info['schedule_sha256']=hashlib.sha256(pinned.tobytes()).hexdigest()
    if pinned is not None:info['gate_source']='Use set_clock_teacher(models/intention_11_5400.pt) for live inference; replay saved indices for the matched weighting comparison.'
    write(main.with_suffix('.json'),info);write(cmd.with_suffix('.json'),info)
    print('SAVED',branch,seed,step,round(elapsed,1),{k:round(v,5)for k,v in val.items() if isinstance(v,float) and ('fixed_arm' in k or 'split' in k)},flush=True)

def train(bank,seed,branch='primary',pinned=None):
    m,opt=make(seed)
    if pinned is not None:m.threshold.fill_(float(IntentMotor.load(R/'models/intention_11_5400.pt',device='cpu').threshold))
    rng=np.random.default_rng(9300+seed)
    draw=hashlib.sha256();prior=sha(R/'inputs/fixed_11_9600.pt');tic=time.monotonic();trace=[];audit={}
    for step in range(1,max(BUDGETS)+1):
        ids=rng.choice(bank.ids['train'],BATCH,replace=False);draw.update(ids.tobytes())
        raw,shift,a=bank.batch(ids)
        # Identical paired shift intervention and index draws across all readouts/loss weights.
        jitter=((np.arange(BATCH)+step)%8==0)
        x=torch.where(torch.as_tensor(jitter,device='cuda')[:,None,None],shift,raw)
        cmd,intent,logits,_,_,_=predictions(m,x)
        if branch=='primary':
            c=(segments(per_tick(m,cmd,a))+segments(per_tick(m,intent,a)))*.5
            pr=stop_probs(logits)
            loss=.5*c[:,10-FIRST].mean()+.5*(pr*c).sum(1).mean()
        else:
            ci=torch.as_tensor(pinned[ids],device='cuda')
            c=(segments(per_tick(m,cmd,a),branch)+segments(per_tick(m,intent,a),branch))*.5
            loss=pick(c,ci).mean()
        if step==2:
            relevant={'motion':m.motion[-1].weight,'issuer':m.issue[-1].weight,'feedback':m.feedback_read.weight,'ordered_motor':m.parent.motor[-1].weight}
            if branch=='primary':relevant.update(path=m.path[-1].weight,direction=m.reference.weight)
            grads=torch.autograd.grad(loss,list(relevant.values()),retain_graph=True)
            audit={k:float(g.norm()) for k,g in zip(relevant,grads)}
            assert all(np.isfinite(x) and x>0 for x in audit.values()),audit
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if step in (1,10) or step%300==0:trace.append([step,float(loss.detach())])
        if step in BUDGETS:
            save(m,bank,seed,step,branch,prior,draw,audit,time.monotonic()-tic,trace.copy(),pinned)
    return m

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['primary','weighting'],default='primary');args=parser.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    bank=Bank()
    if args.phase=='primary':
        for seed in SEEDS:train(bank,seed)
        write(R/'primary.complete',dict(seeds=SEEDS,budgets=BUDGETS))
    else:
        teacher=IntentMotor.load(R/'models/intention_11_5400.pt')
        pinned=np.empty(len(bank.meta),dtype=np.int64)
        for split in ('train','validation'):
            cut,_=get_cuts(teacher,bank,split,float(teacher.threshold));pinned[bank.ids[split]]=cut
        (R/'weighting').mkdir(exist_ok=True)
        np.savez(R/'weighting/frozen_schedule.npz',cut=pinned+FIRST,episode=bank.eids,task=bank.task,begin=bank.meta[:,0].cpu().numpy())
        for seed in SEEDS:
            for branch in ('frame','chunk'):train(bank,seed,branch,pinned)
        write(R/'weighting.complete',dict(seeds=SEEDS,budgets=BUDGETS,schedule=sha(R/'weighting/frozen_schedule.npz')))

if __name__=='__main__':main()
