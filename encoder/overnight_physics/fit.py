"""Fit matched causal readers on source episodes and physically realized action branches."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import Dataset,robot
from motion import Motion,Heads,METHODS
from streams import digest,write,wait

SEEDS=(11,22,33)
STEPS=3200
BATCH=28
WEIGHTS=dict(semantic=.15,recover=.20,anchor=.07,dynamics=.42,physical=.40,subdivision=.12,
             native_image=.30,native_measured=.40,native_correlation=.10)
TECHNIQUES=("original","attention","attention_physical","displacement","observer")


def loss_reg(pred,target):
    return F.smooth_l1_loss(pred,target,beta=.5)


def all_losses(ds,model,heads,w,method,training,drop_path=False):
    x,u,m,sec=w["x"],w["u"],w["mask"],w["sec"]
    if drop_path:m=torch.zeros_like(m)
    z=model(x,u,m,sec)
    end=z[:,-1]
    action,event=heads.current(end)
    arm_target=(w["action"][:,:6]-ds.amu)/ds.asd
    grip=(w["action"][:,-1]>=0).float()
    motor=loss_reg(action[:,:6],arm_target)+.35*F.binary_cross_entropy_with_logits(action[:,-1],grip)
    signed=F.cross_entropy(event,w["event"],weight=end.new_tensor([1.,2.5,2.5]))
    semantic=loss_reg(heads.semantic(end),w["semantic"])
    restore=loss_reg(heads.decoder(end),x[:,-1])
    anchor=loss_reg(end,x[:,-1])
    # All systems fit the same predictive heads, including the head-only controls.
    phys=end.detach() if method in ("attention","original") else end
    predicted,physical=heads.future(phys,w["fa"],w["fm"],w["fdt"])
    actual=w["target"]-x[:,-1,None]
    dyn=loss_reg(predicted/ds.dvec,actual/ds.dvec)
    measured=(robot(w["future_q"])-robot(w["q"])[:,None])/ds.p_scale
    qloss=loss_reg(physical,measured)
    # The four-tick plan splits into its observed first and second two-tick command paths.
    # The intermediate image is a training target, never an encoder input into the initial state.
    if method in ("displacement","observer","attention_physical","original","attention"):
        first=predicted[:,1];middle=w["target"][:,1]
        empty=torch.zeros_like(w["u"][:,:1]);nom=torch.zeros_like(w["mask"][:,:1])
        midz=model(middle[:,None],empty,nom,sec[:,:1])[:,0]
        if method in ("attention","original"):midz=midz.detach()
        c=w["fa"][:,2:3].roll(-2,dims=-2);mk=w["fm"][:,1:2];dt=w["fdt"][:,1:2]
        latter,_=heads.future(midz,c*mk[...,None],mk,dt)
        composition=loss_reg((first+latter[:,0]-predicted[:,2])/ds.dvec[2],torch.zeros_like(first))
    total=motor+.35*signed+WEIGHTS["semantic"]*semantic+WEIGHTS["recover"]*restore+WEIGHTS["anchor"]*anchor+WEIGHTS["dynamics"]*dyn+WEIGHTS["physical"]*qloss+WEIGHTS["subdivision"]*composition
    with torch.no_grad():
        mse=((predicted-actual).square().mean((-1,-2)))
        ref=actual.square().mean((-1,-2))
        ee=((physical-measured)*ds.p_scale).mul(1000)
        vals=dict(arm=(action[:,:6]-arm_target).abs().mean(),grip=((action[:,-1]>=0)==grip.bool()).float().mean(),
                  qmm=ee[...,:3].norm(dim=-1).mean(),jawmm=ee[...,3].abs().mean(),semantic=semantic,
                  visual_rel=mse.sum()/ref.sum().clamp_min(1e-9),event=signed,composition=composition)
    return total,vals


def source_forks(ds,model,heads,method,ids,horizon,view,full=False):
    w=ds.fork_batch(ids,horizon,view,drop_end_action=True)
    x=w["x"];b,k,t,n,d=x.shape
    z=model(x.reshape(-1,t,n,d),w["u"].reshape(-1,t,8,7),w["mask"].reshape(-1,t,8),w["sec"].reshape(-1,t)).reshape(b,k,t,n,d)
    retained=z if method not in ("attention","original") else z.detach()
    initial=retained[:,0,-2];terminal=retained[:,:,-1]
    pred,qpred=heads.future(initial,w["fa"],w["fm"],w["fdt"])
    delta=w["end"]-w["initial"][:,None];scaled=ds.dvec[(4,8).index(horizon)+2]
    observed=heads.measured(initial[:,None].expand_as(terminal),terminal)
    q=w["delta_q"]/ds.p_scale
    # Symmetric within-scene matching uses the same seven realized outcomes for every candidate.
    p=F.normalize((pred/scaled).flatten(-2),dim=-1);target=F.normalize((delta/scaled).flatten(-2),dim=-1)
    logits=(p@target.transpose(1,2))/.18
    labels=torch.arange(k,device=x.device)[None].expand(b,-1).flatten()
    correspondence=.5*(F.cross_entropy(logits.flatten(0,1),labels)+F.cross_entropy(logits.transpose(1,2).flatten(0,1),labels))
    loss=WEIGHTS["native_image"]*loss_reg(pred/scaled,delta/scaled)+WEIGHTS["native_measured"]*(loss_reg(observed,q)+.35*loss_reg(qpred,q))+WEIGHTS["native_correlation"]*correspondence
    if full:return z,observed*ds.p_scale, pred,qpred*ds.p_scale,w
    return loss


@torch.inference_mode()
def validate(ds,m,h,method):
    rng=np.random.default_rng(87654);summary=[]
    for _ in range(12):
        b=ds.batch(*ds.sample_indices(rng,"calibration",32))
        _,vals=all_losses(ds,m,h,b,method,False);summary.append({k:v.item() for k,v in vals.items()})
    mean={k:float(np.mean([r[k] for r in summary])) for k in summary[0]}
    e=[]
    for loc in range(0,len(ds.fork_groups["validation"]),8):
        ids=ds.fork_groups["validation"][loc:loc+8]
        _,est,_,_,w=source_forks(ds,m,h,method,ids,8,0,True)
        err=1000*(est-w["delta_q"]);e.extend(err[...,:3].norm(dim=-1).mean(1).tolist())
    mean["native_mm"]=float(np.mean(e))
    # Common source-only criterion; fixed-step checkpoints are also kept unconditionally.
    mean["criterion"]=mean["arm"]+.025*mean["native_mm"]+.35*mean["visual_rel"]
    return mean


def snapshot(path,method,model,heads,source_sha,step,seed):
    tmp=path.with_suffix(".partial")
    torch.save(dict(method=method,motion=model.state_dict(),heads=heads.state_dict(),step=step,seed=seed,
                    source=source_sha,history=5,seconds_per_control=.05,input="original INERTIA projected 17x32"),tmp)
    tmp.replace(path)


def fit(root,ds,seed,method,steps,source_sha):
    out=root/"results/models";out.mkdir(exist_ok=True,parents=True)
    tag=f"{method}_{seed}";marker=out/(tag+".json")
    if marker.exists():return
    torch.manual_seed(seed);model=Motion(method).cuda()
    # Match auxiliary head initialization exactly, independently of encoder architecture.
    torch.manual_seed(seed+6000);heads=Heads().cuda()
    optimizer=torch.optim.AdamW(list(model.parameters())+list(heads.parameters()),lr=.00028,weight_decay=.004)
    rng=np.random.default_rng(seed+100);begin=time.monotonic();history=[];best=float("inf");audit={}
    for step in range(1,steps+1):
        ix=ds.sample_indices(rng,"train",BATCH,enrich=True);w=ds.batch(*ix)
        drop=rng.random()<.30
        if rng.random()<.12:
            for name in ("x","u","mask","sec"):w[name]=w[name][:,-1:]
            w["mask"]=torch.zeros_like(w["mask"])
        loss,vals=all_losses(ds,model,heads,w,method,True,drop)
        if step%2==0:
            ids=rng.choice(ds.fork_groups["train"],5,replace=False);hr=int(rng.choice([4,8]));v=int(rng.integers(2))
            physical=source_forks(ds,model,heads,method,ids,hr,v)
            if step==2 and method!="original":
                grads=torch.autograd.grad(physical,[p for p in model.parameters()],retain_graph=True,allow_unused=True)
                audit["native_to_encoder"]=float(sum(g.detach().float().square().sum() for g in grads if g is not None).sqrt()) if any(g is not None for g in grads) else 0.
            loss=loss+physical
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if step==2 and method!="original":
            audit["total_to_encoder"]=float(sum(g.grad.detach().float().square().sum() for g in model.parameters() if g.grad is not None).sqrt())
        torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(heads.parameters()),2.0)
        optimizer.step()
        if step in sorted(set([1,400,1000,2000,steps])):
            stats=validate(ds,model,heads,method);history.append(dict(step=step,seconds=round(time.monotonic()-begin,1),validation=stats))
            if stats["criterion"]<best:
                best=stats["criterion"];chosen=step;snapshot(out/(tag+".pt"),method,model,heads,source_sha,step,seed)
            write(out/(tag+".progress.json"),dict(history=history,audit=audit))
            print(tag,step,round(time.monotonic()-begin),round(stats["criterion"],4),flush=True)
    snapshot(out/(tag+".final.pt"),method,model,heads,source_sha,steps,seed)
    write(marker,dict(method=method,seed=seed,updates=steps,chosen=chosen,history=history,gradient=audit,sha=digest(out/(tag+".pt")),final_sha=digest(out/(tag+".final.pt")),seconds=round(time.monotonic()-begin,1),parameters=sum(p.numel() for p in model.parameters())))


def run(root,seeds,methods,steps):
    wait(root/"forks/lock.json")
    ds=Dataset(root)
    packet=root/"results/source_lock.json"
    design=dict(train={k:[ds.rows[i]["id"] for i in v] for k,v in ds.groups.items()},native={k:v.tolist() for k,v in ds.fork_groups.items()},
                original=digest(root/"source/compact/design.json"),forks=digest(root/"forks/lock.json"),protocol=digest(root/"code/PROTOCOL.md"),steps=steps,seeds=list(SEEDS),methods=list(TECHNIQUES),weights=WEIGHTS,
                source_code={n:digest(root/"code"/n) for n in ("fit.py","data.py","motion.py")})
    if packet.exists():assert json.loads(packet.read_text())==design
    else:write(packet,design)
    for seed in seeds:
        for method in methods:
            fit(root,ds,seed,method,steps,digest(packet))
        m=root/"results/models"
        if all((m/f"{name}_{seed}.json").exists() for name in TECHNIQUES):
            write(root/"results"/f"seed_{seed}_lock.json",{name:json.loads((m/f"{name}_{seed}.json").read_text())["sha"] for name in TECHNIQUES})
    if all((root/"results"/f"seed_{s}_lock.json").exists() for s in SEEDS):
        write(root/"results/fit_lock.json",{str(s):digest(root/"results"/f"seed_{s}_lock.json") for s in SEEDS})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seeds",nargs="+",type=int,default=SEEDS);p.add_argument("--methods",nargs="+",choices=TECHNIQUES,default=TECHNIQUES);p.add_argument("--steps",type=int,default=STEPS);args=p.parse_args()
    torch.set_num_threads(2);run(args.root,args.seeds,args.methods,args.steps)
