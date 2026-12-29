"""Visualize a frozen third-panel model on common axes fitted only to its 60 source histories."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from third_model import Surface,load_npz,prep


def enriched(z,lang,ref,model):
    if model is None:return z
    times=torch.linspace(0,1,20,device=z.device)
    return model.path(z,lang)*(1+.5*model.gain.tanh())+model.offset*times[None,:,None]*ref[None,None,:]


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    src=load_npz(folder/"source.npz");test=load_npz(folder/"new.npz")
    models={"intact":None}
    for key,checkpoint in (("true","angle_true_11.pt"),("exchanged","angle_exchanged_11.pt")):
        m=Surface().cuda().eval();m.load_state_dict(torch.load(folder/checkpoint,weights_only=True));models[key]=m
    pars=torch.load(folder/"reference.pt",weights_only=True);ref=pars["ref"].cuda();median,sd=pars["cal"]["angle"]
    x,s,_=prep(src,src)
    with torch.autocast("cuda",enabled=False):
        paths=torch.cat([enriched(s,x["language"],ref,m) for m in models.values()])
        centered=(paths-paths[:,:1]).reshape(-1,4610)
        center=centered.mean(0);centered-=center
        torch.manual_seed(11013);_,singular,axes=torch.pca_lowrank(centered,q=9,center=False,niter=4)
        axes=axes[:,:3];share=(singular[:3]**2/centered.square().sum()).tolist()
        x,z,_=prep(src,test);out={}
        for key,m in models.items():
            a=enriched(z,x["language"],ref,m)
            xyz=(a-a[:,:1]-center)@axes
            vel=F.normalize(a[:,4:]-a[:,:-4],dim=-1,eps=1e-8)
            turns=vel[:,4:]-vel[:,:-4]
            signed=turns@ref;score=torch.tanh((signed-median)/sd);norm=turns.norm(dim=-1)
            out[key]=dict(xyz=xyz.cpu().tolist(),signed=signed.cpu().tolist(),score=score.cpu().tolist(),size=norm.cpu().tolist())
    print(json.dumps(dict(source_rows=60,test_rows=45,seed=11,source_variance_explained=share,axis=ref.norm().item(),
                            source_threshold=median,source_scale=sd,ids=test["ids"].tolist(),surfaces=out),allow_nan=False))


if __name__=="__main__":run(Path(sys.argv[1]))
