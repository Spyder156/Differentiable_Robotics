"""Estimate projection axes only on source observations, independently of displayed native trajectories."""
from pathlib import Path
import argparse
import numpy as np
import torch
from data import Bank
from native import read_actor
from register import sha


def pca(x):
    x=x.float();mean=x.mean(0);center=x-mean;_,s,v=torch.pca_lowrank(center,q=12,center=False,niter=4)
    # Canonical orientation by each axis's greatest-magnitude source loading.
    basis=v[:,:3];sign=basis[basis.abs().argmax(0),torch.arange(3,device=x.device)].sign();basis=basis*sign
    frac=s[:3].square()/center.square().sum();return [v.cpu().numpy()for v in (mean,basis,frac)]


@torch.inference_mode()
def run(root,tag):
    dest=root/"axes";dest.mkdir(exist_ok=True)
    if (dest/(tag+".npz")).exists():return
    b=Bank(root,("train",));net=read_actor(root/"models"/(tag+".pt"))
    torch.manual_seed(764);g=torch.Generator(device="cuda").manual_seed(764)
    t=torch.randint(*b.ranges["train"],(6144,),device="cuda",generator=g);mixed=[]
    for ix in t.split(96):
        with torch.autocast("cuda",dtype=torch.bfloat16):y=net.mix(*b.batch(ix,12,20)[0])
        mixed.append(y[:,-1].float())
    if not (dest/"camera.npz").exists():
        m,v,f=pca(b.fields["visual"][t]);np.savez(dest/"camera.npz",mean=m,basis=v,fraction=f,source_rows=t.cpu().numpy())
    m,v,f=pca(torch.cat(mixed));np.savez(dest/(tag+".npz"),mean=m,basis=v,fraction=f,source_rows=t.cpu().numpy(),weight=sha(root/"models"/(tag+".pt")))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("tag");a=p.parse_args();run(a.root,a.tag)
