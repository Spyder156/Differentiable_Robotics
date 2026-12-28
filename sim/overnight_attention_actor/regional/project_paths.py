"""Project synchronized original high-D physical trajectories; filters share the raw DINO axes."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from native import atomic_json


@torch.inference_mode()
def axis(x):
    x=torch.as_tensor(x,dtype=torch.float,device="cuda");mu=x.mean(0);center=x-mu
    torch.manual_seed(418);_,s,v=torch.pca_lowrank(center,q=min(10,len(x),x.shape[1]),center=False,niter=4)
    v=v[:,:3];v=v*v[v.abs().argmax(0),torch.arange(3,device=x.device)].sign()
    return mu,v,(s[:3].square()/center.square().sum()).cpu().numpy()


def project(study):
    for f in sorted(study.glob("*.npz")):
        if f.stem.endswith("_drawing")or f.name=="subpixel.npz":continue
        dest=study/(f.stem+"_drawing.npz")
        if dest.exists():continue
        out={}
        with np.load(f)as z:
            for space in ("full","compact"):
                for k,variants in (("raw",("raw","ema")),("v1c",("v1c",))):
                    mu,v,frac=axis(z[f"{space}_{k}"])
                    for name in variants:
                        x=torch.as_tensor(z[f"{space}_{name}"],dtype=torch.float32,device="cuda")
                        out[f"{space}_{name}"]=((x-mu)@v).cpu().numpy()
                    out[f"{space}_{k}_variance"]=frac
            for key in ("rgb","ticks","contact","grasp","lift","success","q","a","suite","task","init","front_exact","q_exact","exact_start","exact_end"):out[key]=z[key]
        tmp=dest.with_suffix(".part")
        with tmp.open("wb")as stream:np.savez_compressed(stream,**out)
        tmp.replace(dest)
    (study/"drawings.complete").write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);a=p.parse_args();project(a.study)
