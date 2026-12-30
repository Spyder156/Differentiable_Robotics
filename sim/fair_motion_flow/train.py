"""Train all conditional-flow, vision, history and action parameters in every arm."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Expert,H,MIN_AGE
from source import Bank

BUDGETS=(600,2400,9600)
MODES=("fixed","direct","turn")
SEEDS=(11,22,33)


def record(path,value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)


def objective(model,bank,idx,age,eps,tau,center,joint):
    both=torch.cat((idx-age,idx))
    h=bank.h(model,both)
    old,hnew=h.chunk(2)
    h0,h1=old[:,-1],hnew[:,-1]
    b=len(idx);r=torch.arange(b,device=idx.device)
    noise0=eps[:,:H];noise1=eps[r[:,None],age[:,None]+bank.future]
    n=torch.cat((noise0,noise1))
    target=(bank.targets(both)-model.a_mean)/model.a_sd
    t=tau.repeat(2)
    x=n*(1-t[:,None,None])+target*t[:,None,None]
    v=model.velocity(x,t,h[:,-1])
    flow=(v-(target-n)).square().mean()
    if not joint:
        return flow,flow,None
    forecasts=model.forecast(h[:,-1],n,2)
    p0,p1=forecasts.chunk(2)
    # Same physical future and same noise innovation for both proposed launch times.
    j=torch.arange(4,device=idx.device);valid=age[:,None]+j<H
    held=p0[r[:,None],(age[:,None]+j).clamp_max(H-1)]
    wanted=target[b:,:4];err=[]
    for pred in (held,p1[:,:4]):
        per=F.smooth_l1_loss(pred,wanted,reduction="none",beta=.4)
        per=per[...,:6].mean(-1)+.35*per[...,6]
        err.append((per*valid).sum(-1)/valid.sum(-1))
    advantage=(err[0]-err[1]).detach()
    # Removing the training-set mean benefit at the same age gives both clocks
    # a gradient for differences between situations with the same elapsed time.
    scores=model.score(hnew,model.physical(p0.detach()),age)
    labels=((advantage-center[age]).clamp(-2,2)/.12).sigmoid()
    if model.mode=="fixed":
        prob=(age>=10).float()
        gate=flow.new_zeros(())
    else:
        prob=scores.sigmoid()
        gate=F.binary_cross_entropy_with_logits(scores,labels)
    selected=((1-prob)*err[0]+prob*err[1]).mean()
    return flow+.35*selected+.3*gate,flow,advantage


@torch.inference_mode()
def calibrate(model,bank,seed):
    selected={}
    for lo,hi,task,eid in bank.val_episodes:
        if hi-lo>H and task not in selected:selected[task]=(lo,hi,eid)
    trajectories=[]
    for lo,hi,eid in selected.values():
        indices=torch.arange(lo,hi,device=bank.device)
        states=[];plans=[]
        rng=torch.Generator(device=bank.device).manual_seed(87000+eid)
        for ids in indices.split(192):
            h=bank.h(model,ids)
            eps=torch.randn((len(ids),H,7),generator=rng,device=ids.device)
            plans.append(model.physical(model.forecast(h[:,-1],eps,4)))
            states.append(h)
        h=torch.cat(states);plan=torch.cat(plans)
        logits=np.full((len(h),H),np.nan,dtype=np.float32)
        for age in range(MIN_AGE,H):
            if age>=len(h):break
            ticks=torch.full((len(h)-age,),age,device=h.device)
            logits[age:,age]=model.score(h[age:],plan[:-age],ticks,h[:-age,-1]).float().cpu().numpy()
        trajectories.append(logits)
    def runs(threshold):
        paid=[]
        for scores in trajectories:
            launches=[0]
            for t in range(1,len(scores)):
                age=t-launches[-1]
                if age>=H or (age>=MIN_AGE and scores[t,age]>threshold):launches.append(t)
            paid.append(len(launches))
        return sum(paid)
    goal=sum((len(z)+9)//10 for z in trajectories)
    if model.mode=="fixed":return dict(threshold=0.,fixed_calls=goal,calls=goal,episodes=len(trajectories))
    values=np.concatenate([z[np.isfinite(z)] for z in trajectories])
    thresholds=np.r_[values.min()-1,np.quantile(values,np.linspace(0,1,101)),values.max()+1]
    candidates=[(abs(runs(x)-goal),float(x)) for x in thresholds]
    threshold=min(candidates)[1]
    model.threshold.fill_(threshold)
    return dict(threshold=threshold,calls=runs(threshold),fixed_calls=goal,episodes=len(trajectories))


def fit(root,bank,seed,mode,until):
    folder=root/"runs"/f"{mode}_{seed}";folder.mkdir(exist_ok=True,parents=True)
    complete=folder/f"step{until}.json"
    if complete.exists():return
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=Expert(mode).cuda();bank.normalize(model)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.015)
    rng=torch.Generator(device="cuda").manual_seed(seed*91)
    center=torch.zeros(H,device="cuda");start=0
    resume=folder/"restart.pt"
    grad_receipt={}
    if resume.exists():
        ck=torch.load(resume,weights_only=True,map_location="cpu")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"])
        rng.set_state(ck["rng"]);center.copy_(ck["center"]);start=ck["step"]
        grad_receipt=ck["gradient"]
    clock=time.monotonic()
    for step in range(start+1,until+1):
        idx=bank.draw("train",32,rng)
        age=torch.randint(3,H,(len(idx),),generator=rng,device="cuda")
        eps=torch.randn((len(idx),2*H,7),generator=rng,device="cuda")
        tau=torch.rand((len(idx),),generator=rng,device="cuda")*.998+.001
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,flow,adv=objective(model,bank,idx,age,eps,tau,center,step>300)
        opt.zero_grad(set_to_none=True);loss.backward()
        if step in (1,301):
            for name in ("camera.0.weight","temporal.0.qkv.weight","action_expert.0.qkv.weight","orientation.weight"):
                g=dict(model.named_parameters())[name].grad
                grad_receipt[str(step)+"/"+name]=0. if g is None else float(g.norm())
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step()
        if adv is not None:
            with torch.no_grad():
                counts=torch.bincount(age,minlength=H)
                mean=torch.zeros_like(center).scatter_add_(0,age,adv.float())/counts.clamp_min(1)
                center.copy_(torch.where(counts>0,center*.98+mean*.02,center))
        if step%300==0:
            print(mode,seed,step,round(float(loss),5),round(time.monotonic()-clock,1),flush=True)
    model.eval()
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        cal=calibrate(model,bank,seed)
        vr=torch.Generator(device="cuda").manual_seed(730)
        errors=[]
        for i in range(12):
            idx=bank.draw("validation",48,vr)
            h=bank.h(model,idx)[:,-1]
            eps=torch.randn((len(idx),H,7),generator=vr,device="cuda")
            p=model.physical(model.forecast(h,eps,4));gt=bank.targets(idx)
            errors.append([float((p[...,:6]-gt[...,:6]).abs().mean()),float(((p[...,6]>0)==(gt[...,6]>0)).float().mean())])
    path=folder/f"step{until}.pt"
    tmp=path.with_suffix(".part")
    torch.save(dict(weights=model.state_dict(),mode=mode,seed=seed,step=until),tmp);tmp.replace(path)
    torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),center=center,step=until,gradient=grad_receipt),tmp);tmp.replace(resume)
    record(complete,dict(mode=mode,seed=seed,step=until,seconds=time.monotonic()-clock,
                         calibration=cal,validation=np.mean(errors,axis=0).tolist(),gradient=grad_receipt,
                         parameters=sum(p.numel() for p in model.parameters()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def main(root):
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    bank=Bank(root,"cuda")
    for until in BUDGETS:
        for seed in SEEDS:
            for mode in MODES:
                fit(root,bank,seed,mode,until)
    (root/"fit.complete").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)

