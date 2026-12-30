"""Fit identically supervised direct and signed readouts on strict physical source branches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from observer import Observer
from verify_forks import audit

ROOT=Path("/workspace/fair_teacher")


def load(root):
    groups=audit(root);arrays={k:[] for k in ("vision","text","q","previous","plan","age","fresh","delta","mask","reward")}
    split=[]
    for r in groups["rows"]:
        if not r["strict"]:continue
        base=root/"source"/r["id"]
        with np.load(str(base)+"_now.npz") as e,np.load(str(base)+"_observation.npz") as z:
            for k in ("vision","text","q","previous","plan","age"):arrays[k].append(z[k])
            j=int(np.flatnonzero(e["starts"]==r["candidate"])[0]);fresh=e["plans"][j]
            age=r["age"];off=np.arange(4)+age
            mask=(off<10)
            change=fresh[:4]-z["plan"][off.clip(max=9)]
            arrays["fresh"].append(fresh);arrays["delta"].append(change);arrays["mask"].append(mask)
            goal0,goal1=r["goals"]
            horizon={"goal":300,"object":280,"spatial":220}[r["suite"]]
            speed=(r["steps"][1]-r["steps"][0])/horizon if goal0 and goal1 else 0.
            arrays["reward"].append([goal0-goal1,.1*speed,goal1])
            split.append(r["split"])
    d={k:torch.as_tensor(np.stack(v),device="cuda") for k,v in arrays.items()}
    d["reward"]=d["reward"].float()
    return d,{k:torch.as_tensor(np.flatnonzero(np.array(split)==k),device="cuda") for k in ("train","validation")}


def outputs(m,d,ix):
    return m(*(d[k][ix] for k in ("vision","text","q","previous","plan","age")))


def terms(m,d,ix):
    score,pred,plan,_=outputs(m,d,ix)
    delta=(pred-d["delta"][ix]).square().mean(-1)
    delta=(delta*d["mask"][ix]).sum()/d["mask"][ix].sum().clamp_min(1)
    ordered=F.smooth_l1_loss(plan,d["fresh"][ix],beta=.15)
    adv=d["reward"][ix,:2].sum(-1)
    prob=score.sigmoid()
    # Tied task outcomes produce zero sparse gradient. Every eligible source contributes
    # ordered motor-change targets measured on its genuine, action-matched twin.
    sparse=-(prob*adv).mean()
    prior=(.35*(d["age"][ix].float()-8)).sigmoid()
    loss=2*sparse+.18*delta+.25*ordered+.012*(prob-prior).square().mean()
    return loss,delta+ordered,score


def main(root):
    torch.set_num_threads(2);d,s=load(root);tr,va=s["train"],s["validation"]
    assert len(tr)>5 and len(va)>3
    saved={}
    for mode in ("fixed_direct","fixed_turn"):
        clock=mode.split("_")[1]
        torch.manual_seed(11)
        model=Observer(d["vision"].shape[-1],d["text"].shape[-1],clock).cuda()
        model.qmean.copy_(d["q"][tr].mean((0,1)));model.qsd.copy_(d["q"][tr].std((0,1)).clamp_min(.02))
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.02)
        rng=torch.Generator(device="cuda").manual_seed(289)
        snapshots=root/"source_candidates";snapshots.mkdir(exist_ok=True)
        best=None;stats=[]
        for step in range(601):
            if step:
                ids=tr[torch.randint(len(tr),(min(len(tr),32),),generator=rng,device="cuda")]
                loss,_,_=terms(model,d,ids)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
            if step not in (0,100,300,600):continue
            torch.save(dict(state=model.state_dict(),mode=clock,step=step,vision_dim=d["vision"].shape[-1],
                            text_dim=d["text"].shape[-1]),snapshots/f"{clock}_step{step}.pt")
            with torch.no_grad():
                _,aux,scores=terms(model,d,va);chosen=scores.argsort(descending=True)[:len(va)//2]
                physical=d["reward"][va]
                goals=int(physical[:,2].sum()+physical[chosen,0].sum())
                utility=float(physical[chosen,:2].sum())
                key=(utility,-float(aux),-step)
                if best is None or key>best:
                    best=key;selected=step
                    torch.save(dict(state=model.state_dict(),mode=clock,step=step,
                                    vision_dim=d["vision"].shape[-1],text_dim=d["text"].shape[-1]),root/f"{clock}.pt")
                stats.append(dict(step=step,goals=goals,selected_early=len(chosen),
                                  advantage_return=utility,validation_aux=float(aux)))
        with torch.no_grad():
            for p in model.parameters():p.grad=None
        # Isolate the true binary-outcome path separately from auxiliary supervision.
        rec={}
        score,_,_,_=outputs(model,d,tr)
        loss=-(score.sigmoid()*d["reward"][tr,0]).mean()
        loss.backward()
        for name in ("visual.0.1.weight","visual.1.1.weight","qkv.weight","path.0.weight","orientation.weight"):
            grad=dict(model.named_parameters())[name].grad
            rec[name]=float(grad.norm()) if grad is not None else 0.
        saved[clock]=dict(steps=stats,selected=selected,gradient_from_binary_goal_only=rec,
                          sha256=hashlib.sha256((root/f"{clock}.pt").read_bytes()).hexdigest())
    result=dict(train=len(tr),validation=len(va),models=saved)
    (root/"fit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":main(ROOT)

