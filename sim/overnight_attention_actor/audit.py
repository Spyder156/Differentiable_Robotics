"""Held-demonstration tests of temporal access, modality reliance, and ordered native commands."""
from pathlib import Path
import argparse, json
import numpy as np
import torch
from data import Bank
from native import read_actor,atomic_json
from register import sha


def events(truth,pred):
    ref=np.flatnonzero(np.diff(truth)!=0)+1;got=np.flatnonzero(np.diff(pred)!=0)+1
    # Maximum cardinality in the ordered, same-direction 2-tick window.
    matches=0;unused=set(range(len(got)))
    for i in ref:
        choices=[j for j in sorted(unused) if abs(got[j]-i)<=2 and pred[got[j]]==truth[i]]
        if choices:unused.remove(choices[0]);matches+=1
    return [len(ref),len(got),matches]


def alter(obs,mode,wrong_language,model):
    z,q,p,t,lang=obs
    if mode=="wrong_goal":lang=wrong_language
    elif mode=="no_camera":z=model.vm[None,None].expand_as(z)
    elif mode=="no_proprio":q=model.qm[None,None].expand_as(q)
    elif mode=="no_prior":p=p*0
    elif mode=="no_jaw":q=q.clone();q[...,-2:]=0
    elif mode=="no_time":t=t*0
    elif mode=="static_camera":z=z[:,-1:].expand_as(z)
    elif mode=="shuffle_cells":
        cells=z[:,:,256:].reshape(*z.shape[:2],16,128)
        z=torch.cat([z[:,:,:256],cells.roll(5,2).flatten(2)],2)
    return z,q,p,t,lang


@torch.inference_mode()
def audit(root,tag,bank):
    weights=root/"models"/(tag+".pt");model=read_actor(weights);out={}
    for split in bank.episodes:
        eps=bank.episodes[split]
        starts=torch.tensor([i for _,_,first,n in eps for i in range(first,first+n,10)],device="cuda")
        sums={k:np.zeros(4) for k in ("observed","wrong_goal","no_camera","no_proprio","no_prior","no_jaw","no_time","static_camera","shuffle_cells")}
        traces=[];target=[];access=None
        for ix in starts.split(96):
            obs,a,_,ok,_,_=bank.batch(ix,model.cfg.history,model.cfg.horizon)
            if access is None:
                aa=[x[:8].clone()for x in obs];bb=[x.clone()for x in aa];cut=6
                for j in range(3):bb[j][:,cut:]=bb[j][:,cut:].roll(1,0)
                bb[3][:,cut:]+=23
                u=model.mix(*aa);v=model.mix(*bb)
                prefix_change=float((u[:,:cut]-v[:,:cut]).abs().max())
                if model.visual.causal:assert prefix_change<.0001, (tag,prefix_change)
                access=dict(tested=8,cutoff=cut,max_initial_mixed_change=prefix_change,strictly_causal=model.visual.causal)
            task=bank.fields["task"][ix];wrong=bank.language[(task//10)*10+(task%10+3)%10]
            assert ((wrong-obs[-1]).abs().sum(1)>0).all()
            for k in sums:
                with torch.autocast("cuda",dtype=torch.bfloat16):u=model.mix(*alter(obs,k,wrong,model));pred=model.native(model.plan(u)[0].float())[:,:10]
                valid=ok[:,:10];true=a[:,:10];err=(pred[...,:6]-true[...,:6]).abs().mean(-1)
                diff=(pred[...,6]!=true[...,6]);sums[k]+=np.array([float((err*valid).sum()),float((diff*valid).sum()),int(valid.sum()),float((true[...,6][valid]>0).sum())])
                if k=="observed":traces.append(pred[...,6][valid].cpu().numpy());target.append(true[...,6][valid].cpu().numpy())
        truth=np.concatenate(target);pred=np.concatenate(traces);assert len(truth)==sum(n for _,_,_,n in eps)
        i=0;tot=np.zeros(3,int)
        for _,_,_,n in eps:tot+=events(truth[i:i+n],pred[i:i+n]);i+=n
        out[split]=dict(episodes=len(eps),access=access,ablation={k:dict(arm_mae=v[0]/v[2],jaw_error=v[1]/v[2],ticks=int(v[2]))for k,v in sums.items()},
                      demonstrated_switches=int(tot[0]),predicted_switches=int(tot[1]),matched_direction_tolerance_two=int(tot[2]),
                      jaw_balanced_accuracy=float(np.mean([(pred[truth==val]==val).mean()for val in (-1,1)])))
    return dict(tag=tag,weights=sha(weights),design="Canonical nonoverlapping ten-control execution on observed expert histories. No predicted action is written back to the demonstration. Each wrong-goal intervention substitutes a different language instruction from the same suite (task index +3 modulo 10). Missing camera and proprio are replaced with source averages.",splits=out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("tags",nargs="+");a=p.parse_args()
    dest=a.root/"offline";dest.mkdir(exist_ok=True);bank=Bank(a.root,("validation","unseen"))
    for tag in a.tags:
        path=dest/(tag+".json")
        if not path.exists():atomic_json(path,audit(a.root,tag,bank));print(tag,flush=True)
