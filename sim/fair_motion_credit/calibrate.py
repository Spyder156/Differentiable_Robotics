"""Replay the free renewal process on measured validation sensor tapes without terminal labels."""
import numpy as np
import torch
from pixel_model import HISTORY,MIN_AGE,MAX_AGE


@torch.inference_mode()
def encode(model,tape):
    device=next(model.parameters()).device
    as_tensor=lambda x:torch.as_tensor(x,device=device)
    q=as_tensor(tape['q']);previous=as_tensor(tape['prev']);lang=as_tensor(tape['language']).reshape(1,512)
    banks=[[],[]]
    for s in range(0,len(q),48):
        frames=[as_tensor(tape[k][s:s+48]) for k in ('front','wrist')]
        for dest,feat in zip(banks,model.frame_tokens(*frames)):dest.append(feat)
    f,w=[torch.cat(v) for v in banks];history=[]
    for s in range(0,len(q),32):
        times=torch.arange(s,min(s+32,len(q)),device=device)
        idx=(times[:,None]+torch.arange(1-HISTORY,1,device=device)).clamp_min(0)
        history.append(model.encode_tokens(f[idx],w[idx],q[idx],previous[idx],lang.expand(len(idx),-1)))
    return torch.cat(history)


@torch.inference_mode()
def scores(model,tape,plans):
    h=encode(model,tape)
    if plans is None:plans=model.native(model.forecasts(h[:,-1]))
    n=len(plans);device=h.device
    table=np.full((n,MAX_AGE+1),np.nan,'f')
    for age in range(MIN_AGE,min(n,MAX_AGE)):
        for first in range(age,n,128):
            last=min(n,first+128);idx=torch.full((last-first,1),HISTORY-1,device=device)
            u=model.logit(h[first:last],idx,torch.full_like(idx,age),plans[first-age:last-age])
            table[first:last,age]=u[:,0].cpu().numpy()
    return table


def replay(table,cutoffs,keep=False):
    last=np.zeros(len(cutoffs),int);counts=np.ones(len(cutoffs),int);intervals=[]
    for tick in range(1,len(table)):
        age=tick-last
        launches=(age==MAX_AGE)|((age>=MIN_AGE)&(table[tick,age]>cutoffs))
        if keep and launches[0]:intervals.append(int(age[0]))
        counts+=launches;last[launches]=tick
    return counts,intervals


@torch.inference_mode()
def calibrate(model,tapes,plans):
    tables=[scores(model,t,pl) for t,pl in zip(tapes,plans)]
    legal=np.concatenate([a[np.isfinite(a)] for a in tables])
    candidates=np.unique(np.r_[np.quantile(legal,np.linspace(0,1,257)),-10000.,0.,10000.].astype('f'))
    fixed=sum((len(t)+9)//10 for t in tables)
    total=sum(replay(t,candidates)[0] for t in tables)
    ix=min(range(len(total)),key=lambda j:(abs(total[j]-fixed),abs(candidates[j]),candidates[j]))
    value=float(candidates[ix]);model.threshold.fill_(value);episodes=[]
    for t,a in zip(tapes,tables):
        calls,intervals=replay(a,np.array([value]),True)
        episodes.append(dict(id=str(t['id']),steps=len(a),calls=int(calls[0]),intervals=intervals))
    return dict(threshold=value,calls=int(total[ix]),fixed10=fixed,steps=sum(len(t) for t in tables),
                legal_scores=len(legal),candidates=len(candidates),episodes=episodes)


@torch.inference_mode()
def streaming_check(parent,model,recipe,tapes,plans):
    from runtime import ReturnPolicy
    rows=[]
    for tape,plan in zip(tapes,plans):
        if '_t00_i07_uniform' not in str(tape['id']):continue
        table=scores(model,tape,plan)
        steps=min(80,len(table));policy=ReturnPolicy(parent,model,recipe)
        origin=None;score_errors=[];separate_origin=None;autonomous=[]
        cutoff=float(model.threshold)
        for t in range(steps):
            _,meta=policy.step(tape['front'][t],tape['wrist'][t],tape['q'][t],tape['prev'][t],tape['language'],t)
            age=meta['pre_age']
            if meta['utility'] is not None:score_errors.append(abs(meta['utility']-table[t,age]))
            if separate_origin is None:should=True
            else:
                bank_age=t-separate_origin
                should=bank_age==MAX_AGE or (bank_age>=MIN_AGE and table[t,bank_age]>cutoff)
            if should:separate_origin=t
            if should!=meta['start']:autonomous.append(t)
        rows.append(dict(id=str(tape['id']),observations=steps,elected_mismatches=autonomous,
                         evaluated_scores=len(score_errors),max_score_error=float(max(score_errors,default=0))))
    return rows
