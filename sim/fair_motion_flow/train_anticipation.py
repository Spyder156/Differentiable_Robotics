"""Matched, phase-complete training with real ordered action-conditioned sensor targets."""
import hashlib
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from anticipation import AnticipatingExpert,measure
from model import H
from source import Bank
from train import calibrate,record

ROOT=Path("/workspace/fair_anticipation")


class AllPhases(Bank):
    def __init__(self,root,device):
        super().__init__(root,device)
        starts,counts=self.lo.unique_consecutive(return_counts=True)
        self.hi=(starts+counts-1).repeat_interleave(counts)
        self.eligible["train"]=self.normal
        self.eligible["validation"]=torch.cat([torch.arange(lo,hi,device=device) for lo,hi,_,_ in self.val_episodes])


def masked_mean(value,valid):
    return (value*valid).sum()/valid.sum().clamp_min(1)


def objective(model,bank,idx,age,eps,tau,center,joint,sensor_weight=.4):
    # The first source row can train a launch. It cannot supervise a past decision.
    age=age.minimum(idx-bank.lo[idx])
    origin=idx-age
    both=torch.cat((origin,idx))
    h=bank.h(model,both);old,current=h.chunk(2)
    b=len(idx);r=torch.arange(b,device=idx.device)
    j=bank.future
    absolute=both[:,None]+j
    valid=absolute<=bank.hi[both,None]
    physical=bank.a[absolute.minimum(bank.hi[both,None])]
    target=(physical-model.a_mean)/model.a_sd
    noise=torch.cat((eps[:,:H],eps[r[:,None],age[:,None]+j]))
    t=tau.repeat(2)[:,None,None]
    noisy=noise*(1-t)+target*t
    vel=model.velocity(noisy,t[:,0,0],h[:,-1])
    flow=masked_mean((vel-target+noise).square().mean(-1),valid)
    # Four distributed offsets per launch; new draws contain all twenty offsets over training.
    offsets=(torch.arange(0,H,5,device=idx.device)[None,:]+(both%5)[:,None])
    physical_future=both[:,None]+offsets+1
    available=physical_future<=bank.hi[both,None]
    true=measure(bank,physical_future.minimum(bank.hi[both,None]),model)-h[:,-1:,96:].detach()
    pred=model.anticipate(h[:,-1],physical)[torch.arange(2*b,device=idx.device)[:,None],offsets]
    def sensory_loss(error):
        return masked_mean(error[...,:96].square().mean(-1)*16+error[...,96:].square().mean(-1),available)
    dyn=sensory_loss(pred-true)
    base=sensory_loss(true)
    stats=dict(ordered_flow=flow,ordered_sensor=dyn,persistence_sensor=base,valid=valid.float().mean(),
               start=(idx==bank.lo[idx]).float().mean(),end=(idx+H>bank.hi[idx]).float().mean())
    if not joint: return flow+sensor_weight*dyn,stats,None
    forecasts=model.forecast(h[:,-1],noise,2);p0,p1=forecasts.chunk(2)
    k=torch.arange(4,device=idx.device)
    overlap=valid[b:,:4]&(age[:,None]+k<H)
    held=p0[r[:,None],(age[:,None]+k).clamp_max(H-1)]
    err=[]
    for proposal in (held,p1[:,:4]):
        e=F.smooth_l1_loss(proposal,target[b:,:4],reduction="none",beta=.4)
        p=e[...,:6].mean(-1)+.35*e[...,6]
        err.append((p*overlap).sum(-1)/overlap.sum(-1).clamp_min(1))
    eligible=(age>=3)&overlap.any(-1)
    advantage=(err[0]-err[1]).detach()
    if model.mode=="fixed":
        prob=(age>=10).float();gate=flow.new_zeros(())
    else:
        logits=model.score(current,model.physical(p0.detach()),age,old[:,-1])
        label=((advantage-center[age]).clamp(-2,2)/.12).sigmoid()
        gate=masked_mean(F.binary_cross_entropy_with_logits(logits,label,reduction="none"),eligible)
        prob=logits.sigmoid()
    selected=masked_mean((1-prob)*err[0]+prob*err[1],eligible)
    return flow+sensor_weight*dyn+.35*selected+.3*gate,stats,(age[eligible],advantage[eligible])


def fit(bank,seed,mode,root=ROOT,sensor_weight=.4,condition_actions=True):
    folder=root/"runs"/f"{mode}_{seed}";folder.mkdir(parents=True,exist_ok=True)
    final=folder/"step9600.json"
    if final.exists():return
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    m=AnticipatingExpert(mode,condition_actions).cuda();bank.normalize(m)
    rng=torch.Generator(device="cuda").manual_seed(seed*91)
    optim=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.015)
    center=torch.zeros(H,device="cuda");history={};clock=time.monotonic()
    for step in range(1,9601):
        idx=bank.draw("train",32,rng)
        age=torch.randint(3,H,(len(idx),),generator=rng,device="cuda")
        eps=torch.randn(len(idx),2*H,7,generator=rng,device="cuda")
        tau=torch.rand(len(idx),generator=rng,device="cuda")*.998+.001
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,stats,adv=objective(m,bank,idx,age,eps,tau,center,step>300,sensor_weight)
        optim.zero_grad(set_to_none=True);loss.backward()
        if step in (1,301):
            history[step]={name:(float(p.grad.norm()) if p.grad is not None else 0.) for name,p in m.named_parameters()
                           if name in ("dynamics_input.weight","camera.0.weight","temporal.0.qkv.weight","orientation.weight","mixture.0.weight")}
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.0);optim.step()
        if adv is not None:
            with torch.no_grad():
                age2,a=adv
                counts=torch.bincount(age2,minlength=H)
                means=torch.zeros_like(center).scatter_add_(0,age2,a.float())/counts.clamp_min(1)
                center.copy_(torch.where(counts>0,center*.98+means*.02,center))
        if step%1200==0:
            print(mode,seed,step,{k:round(float(v),4) for k,v in stats.items()},flush=True)
    m.eval()
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        cal=calibrate(m,bank,seed)
        vr=torch.Generator(device="cuda").manual_seed(739)
        validation={}
        for _ in range(32):
            idx=bank.draw("validation",48,vr);age=torch.randint(3,H,(len(idx),),generator=vr,device="cuda")
            eps=torch.randn(len(idx),2*H,7,generator=vr,device="cuda")
            tau=torch.rand(len(idx),generator=vr,device="cuda")
            _,stats,_=objective(m,bank,idx,age,eps,tau,center,True,sensor_weight)
            for k,v in stats.items():validation[k]=validation.get(k,0.)+float(v)/32
    path=folder/"step9600.pt";tmp=path.with_suffix(".part")
    torch.save(dict(weights=m.state_dict(),mode=mode,seed=seed,step=9600),tmp);tmp.replace(path)
    record(final,dict(mode=mode,seed=seed,step=9600,seconds=time.monotonic()-clock,calibration=cal,
                      sensor_loss_weight=sensor_weight,ordered_actions_to_dynamics=condition_actions,
                      validation=validation,gradient=history,parameters=sum(p.numel() for p in m.parameters()),
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    bank=AllPhases(ROOT,"cuda")
    for seed in (11,22,33):
        for mode in ("fixed","direct","turn"):fit(bank,seed,mode)
    (ROOT/"fit.complete").touch()


if __name__=="__main__":main()

