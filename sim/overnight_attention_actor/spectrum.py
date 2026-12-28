"""Separate visual path smoothness from loss of representational variation."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from data import Bank
from native import read_actor,atomic_json
from register import sha


@torch.inference_mode()
def spectrum(x):
    x=x.float();x=x-x.mean(0)
    cov=x@x.T if len(x)<x.shape[1]else x.T@x
    values=torch.linalg.eigvalsh(cov.double()).flip(0).clamp_min(0);v=values/values.sum().clamp_min(1e-12)
    entropy=float(torch.exp(-(v*v.clamp_min(1e-20).log()).sum()));pr=float(1/v.square().sum().clamp_min(1e-30))
    frac=v.cumsum(0)
    return dict(observations=len(x),width=x.shape[1],top_one=float(frac[0]),top_three=float(frac[min(2,len(v)-1)]),top_ten=float(frac[min(9,len(v)-1)]),
                entropy_effective_rank=entropy,participation_rank=pr,axes_for_90pct=int((frac<.9).sum())+1,axes_for_95pct=int((frac<.95).sum())+1)


@torch.inference_mode()
def actor(root,tag):
    d=root/"spectrum";d.mkdir(exist_ok=True);out=d/(tag+".json")
    if out.exists():return
    b=Bank(root,("train",));net=read_actor(root/"models"/(tag+".pt"));g=torch.Generator(device="cuda").manual_seed(764)
    ids=torch.randint(*b.ranges["train"],(6144,),device="cuda",generator=g);mixed=[]
    for t in ids.split(96):
        with torch.autocast("cuda",dtype=torch.bfloat16):y=net.mix(*b.batch(t,12,20)[0])
        mixed.append(y[:,-1].float())
    if not (d/"camera.json").exists():atomic_json(d/"camera.json",spectrum(b.fields["visual"][ids]))
    atomic_json(out,dict(tag=tag,source_only=spectrum(torch.cat(mixed)),checkpoint=sha(root/"models"/(tag+".pt")),
                scope="Centered covariance on the same 6144 sampled source control times across 30 instructions. Report both variance concentrated in three axes and covariance participation. This sample mixes physical episodes and does not estimate a single trajectory's dimension."))


@torch.inference_mode()
def physical(study):
    result={}
    for path in sorted(study.glob("*.npz")):
        if path.stem.endswith("_drawing"):continue
        with np.load(path)as f:
            result[path.stem]={k:spectrum(torch.as_tensor(f[k],device="cuda"))for k in ("full_raw","full_ema","full_v1c","compact_raw","compact_ema","compact_v1c")}
    assert len(result)==8;atomic_json(study/"spectrum.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("actor","physical"));p.add_argument("root",type=Path);p.add_argument("--tag");a=p.parse_args()
    if a.command=="actor":actor(a.root,a.tag)
    else:physical(a.root)
