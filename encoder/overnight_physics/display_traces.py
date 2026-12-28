"""Fit display coordinates on source episodes, then export genuine camera movies and embedded trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from fit import TECHNIQUES
from optical_windows import represent,gpu
from raw_control import RawReader
from streams import wait,write,digest,shift
from servo_head import load


def ema(x,lam=.25):
    y=[x[0]]
    for f in x[1:]:y.append(y[-1]*(1-lam)+lam*f)
    return torch.stack(y)

@torch.inference_mode()
def main(root):
    wait(root/"results/seed_11_lock.json");wait(root/"core/dino/SHA256SUMS");base=root/"results/display";base.mkdir(exist_ok=True)
    raw=RawReader(root);cameras={k:load(root,k,11) for k in ("original","attention_physical","displacement","observer")}
    design=json.loads((root/"source/compact/design.json").read_text());split=json.loads((root/"core/previous_split.json").read_text());src=set(split["source_ids"])
    examples=[]
    for k in sorted(src):examples.extend(sorted((r for r in design["splits"]["train"] if r["task"]==k),key=lambda r:r["id"])[:3])
    c={k:[] for k in ["dino",*cameras]}
    for row in examples:
        with np.load(root/"source/compact/episodes"/row["file"]) as f:
            t=len(f["a"]);b=gpu(f["inertia"]);d=gpu(f["raw"]);a=gpu(f["a"]);idx=torch.linspace(5,t-1,24,device="cuda").long()[:,None]-torch.arange(4,-1,-1,device="cuda")
            c["dino"].append(d[idx[:,-1]].flatten(1))
            for key,m in cameras.items():
                x=b[idx];u=x.new_zeros(len(idx),5,8,7);u[:,:,0]=a[idx-1];mask=torch.zeros(len(idx),5,8,device="cuda",dtype=torch.bool);mask[:,1:,0]=True
                c[key].append(m(x,u,mask,torch.arange(5,device="cuda")[None].expand(len(idx),-1)/20)[:,-1].flatten(1))
    basis={};colors={}
    for key,pts in c.items():
        a=torch.cat(pts);mu=a.mean(0);cov=(a-mu).T@(a-mu);el,d=torch.linalg.eigh(cov);basis[key]=(mu,d[:,-3:].flip(1),el[-3:].flip(0)/el.clamp_min(0).sum())
        patch=a.reshape(-1,17,32)[:,1:].reshape(-1,32);mean=patch.mean(0);_,W=torch.linalg.eigh((patch-mean).T@(patch-mean));W=W[:,-3:].flip(1)
        projected=(patch-mean)@W;colors[key]=(mean,W,torch.quantile(projected,.02,dim=0),torch.quantile(projected,.98,dim=0))
    requested=[]
    for part in ("train","held_instruction"):
        for task in range(40):
            with np.load(root/"shards"/f"task_{task}.npz") as f:
                index=f["index"];valid=np.where((index[:,0]==(0 if part=="train" else 2)))[0]
                if not len(valid) or (part=="train" and task not in src):continue
                j=int(valid[0]);rgb=f["rgb"][j];prev=gpu(f["prev"][j]);q=f["q"][j];action=f["actions"][j]
                info=index[j]
            opt=np.stack([shift(im,f"night-camera-opt/{info[2]}/{info[3]-4+i}") for i,im in enumerate(rgb)])
            with np.load(root/"optical"/f"task_{task}.npz") as f:iv=gpu(f["cells"][j])
            rawcells=gpu(raw(np.concatenate([rgb,opt]))).reshape(2,28,17,32)
            paths={"dino":rawcells,"dino_ema":torch.stack([ema(a) for a in rawcells])}
            for key,m in cameras.items():paths[key]=represent(m,iv,prev[None].expand(2,-1,-1))
            out={}
            for key,f in paths.items():
                flat=f.flatten(2);b=basis["dino" if key=="dino_ema" else key]
                cm,cw,lo,hi=colors["dino" if key=="dino_ema" else key];col=(f[:,:,1:]-cm)@cw
                out[key+"_grid"]=(255*((col-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)).byte().cpu().numpy().reshape(2,28,4,4,3)
                pc=(flat-b[0])@b[1];out[key+"_pcs"]=pc.cpu().numpy();out[key+"_retained"]=b[2].cpu().numpy();v=flat[:,1:]-flat[:,:-1]
                out[key+"_turns"]=torch.nn.functional.cosine_similarity(v[:,1:],v[:,:-1],dim=-1).clamp(-1,1).acos().mul(180/np.pi).cpu().numpy()
                out[key+"_true_delta"]=v[0].norm(dim=-1).cpu().numpy();out[key+"_nuisance_delta"]=(flat[0]-flat[1]).norm(dim=-1).cpu().numpy()
            p=base/(part+".npz");np.savez_compressed(p,rgb=rgb,rgb_shift=opt,q=q,actions=action,**out)
            requested.append(dict(part=part,task=task,index=info.tolist(),file=p.name,sha=digest(p)));break
    write(base/"complete.json",dict(rows=requested,source_examples=[r["id"] for r in examples],axes="Three source-fitted principal axes of the original 544-dimensional representation. Raw and causal EMA-DINO share the same axes. Each different learned encoder has its own basis. Full-space turn values are discrete finite-difference angles, not proof of differentiability."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);main(a.root)
