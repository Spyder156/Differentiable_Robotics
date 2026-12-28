"""Reproduce deployed ACT proposals from their exact measured inputs and test sensor sensitivity."""
from collections import defaultdict
from pathlib import Path
import argparse,json
import numpy as np
import torch
from native import read_actor,atomic_json
from register import sha


def as_tensor(x):return torch.as_tensor(x,device="cuda")


@torch.inference_mode()
def inspect(root,tag):
    out=root/"live_audit";out.mkdir(exist_ok=True);dest=out/(tag+".json")
    if dest.exists():return
    net=read_actor(root/"models"/(tag+".pt"));torch.set_float32_matmul_precision("highest")
    with np.load(root/"inputs/text_clip.npz")as f:lang=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
    lbank=as_tensor(lang.astype("f"));sums=defaultdict(lambda:np.zeros(4));checked=[];count=0
    for path in sorted((root/"native").glob("*_"+tag+".npz")):
        with np.load(path)as z:
            q=z["q"];a=z["a"];v=z["z"];t=z["launch"];plan=z["proposal"];task=int(z["task_index"]);terms=z["terminals"];exposure=str(z["exposure"])
            now_contact=z["finger"][t][:,terms].any((1,2));now_held=(z["grasp"][t][:,terms]&(z["rise"][t][:,terms]>=.025)).any(1)
        prev=np.concatenate([np.zeros((1,7),"f"),a[:-1]],0);ix=np.maximum(0,t[:,None]+np.arange(-11,1))
        measured=as_tensor(v[ix].astype("f")),as_tensor(q[ix]),as_tensor(prev[ix]),as_tensor(ix),lbank[task].expand(len(t),-1)
        def predict(obs):
            with torch.autocast("cuda",dtype=torch.bfloat16):return net.native(net.plan(net.mix(*obs))[0].float())
        for j in sorted(set((0,len(t)//2,len(t)-1))):
            exact=predict(tuple(x[j:j+1]for x in measured))[0].cpu().numpy();err=np.abs(exact-plan[j]);checked.append(dict(case=path.stem,t=int(t[j]),max_arm=float(err[:,:6].max()),jaw_disagreements=int((err[:,6]>0).sum())))
        original=predict(measured);visual,pose,prior,dt,text=measured
        for change in ("measured_jaw","previous_jaw","both_jaws","wrong_instruction","repeat_current_image"):
            x=visual;y=pose;u=prior;l=text
            if change in ("measured_jaw","both_jaws"):
                y=y.clone();y[...,6:]=net.qm[6:]
            if change in ("previous_jaw","both_jaws"):
                u=u.clone();u[...,6]=0
            if change=="wrong_instruction":l=lbank[(task//10)*10+(task%10+3)%10].expand(len(dt),-1)
            if change=="repeat_current_image":x=x[:,-1:].expand_as(x)
            cmp=predict((x,y,u,dt,l));arm=(cmp[:,:10,:6]-original[:,:10,:6]).abs().mean((1,2)).cpu().numpy()
            jaw=(cmp[:,:10,6]!=original[:,:10,6]).float().mean(1).cpu().numpy()
            for stage,ids in (("all",np.ones(len(t),bool)),("free",~now_contact),("touch_without_lift",now_contact&~now_held),("held_target",now_held)):
                sums[(exposure,stage,change)]+=np.array((arm[ids].sum(),jaw[ids].sum(),ids.sum(),int(ids.any())))
        count+=1
    assert count==80
    summary={"|".join(k):dict(mean_arm_command_change=float(v[0]/v[2])if v[2]else None,changed_jaw_fraction=float(v[1]/v[2])if v[2]else None,queries=int(v[2]),episodes=int(v[3])) for k,v in sums.items()}
    data=dict(tag=tag,episodes=count,weights=sha(root/"models"/(tag+".pt")),singleton_queries=len(checked),exact_plans=sum(v["max_arm"]==0 and v["jaw_disagreements"]==0 for v in checked),
              maximum_arm_replay_error=max(v["max_arm"]for v in checked),changed_replay_jaw=sum(v["jaw_disagreements"]for v in checked),results=summary,checks=checked,
              scope="Three actual native decision points per 80 episodes are independently reproduced at the deployed singleton actor batch shape. All native decisions receive same-batch counterfactual sensor substitutions. Named contact/lift state is revealed only after the physical run and is used solely to describe sensitivity; this replay does not measure a counterfactual task success.")
    atomic_json(dest,data);print(tag,data["exact_plans"],"/",len(checked),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("tag");a=p.parse_args();inspect(a.root,a.tag)
