"""A matched stock DINOv2 and INERTIA camera comparison that uses all output channels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model

import train as base
from network import Camera, InertiaRefiner

class Head(InertiaRefiner):
    def __init__(self,words):
        super().__init__(words)
        self.project=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,96))

def load_camera(root,name):
    if name=="inertia":return Camera(root).cuda().eval().backbone
    if name=="dino":return Dinov2Model.from_pretrained(str(root/"dino"),local_files_only=True).cuda().eval()
    raise ValueError(name)

@torch.inference_mode()
def cells(camera,images):
    raw=images.permute(0,3,1,2).float()/255
    raw=F.interpolate(raw,(112,112),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    mean=raw.new_tensor([.485,.456,.406])[None,:,None,None]
    std=raw.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        hidden=camera(pixel_values=(raw-mean)/std).last_hidden_state
        patch=hidden[:,1:].reshape(-1,8,8,768).permute(0,3,1,2)
        regions=F.avg_pool2d(patch,4).flatten(2).transpose(1,2)
        return torch.cat([hidden[:,:1].expand(-1,4,-1),regions],-1).float()

class Data:
    def __init__(self,root,source,kind,cfg):
        camera=load_camera(root,kind);fields={k:[] for k in ("robot","plan","actions","task","episode","split","tick")}
        seen=set(cfg["source_public_ids"]);visual=[]
        for p in sorted(source.glob("*.npz")):
            label,t,e=p.stem.split("_");t=int(t)
            with np.load(p) as z:
                n=len(z["ticks"]);picture=torch.as_tensor(z["rgb"],device="cuda")
                visual.append(cells(camera,picture.flatten(0,2)).reshape(n,3,2,4,1536).half().cpu())
                for k in ("robot","plan","actions"):fields[k].append(z[k])
                for k,value in (("task",t),("episode",int(e)),("split",(0 if label=="train" else 1) if t in seen else 2)):
                    fields[k].append(np.full(n,value,dtype=np.int64))
                fields["tick"].append(z["ticks"])
        self.fixed=torch.cat(visual).cuda()
        self.d={k:torch.tensor(np.concatenate(v),device="cuda") for k,v in fields.items()}
        self.splits=[torch.where(self.d["split"]==i)[0].cpu().numpy() for i in range(3)]
        if list(map(len,self.splits))!=[864,132,660]:raise ValueError("Unexpected split")
        self.history=True

    def batch(self,ii,unused=None):
        if unused is not None:raise ValueError("Frozen backbones only")
        x=self.fixed[ii]
        if not self.history:x=x[:,-1:].expand(-1,3,-1,-1,-1)
        d=self.d
        return (x,d["task"][ii]),d["robot"][ii],d["plan"][ii],d["actions"][ii]

def fit(root,source,kind):
    spec=json.loads((root/"pilot_protocol.json").read_text())
    ds=Data(root,source,kind,spec)
    for mode in ("current","history"):
        ds.history=mode=="history"
        out=root/"cameras"/(kind+"_"+mode);out.mkdir(parents=True,exist_ok=True)
        for name in ("tasks.json","text_clip.npz"):
            p=out/name
            if not p.exists():p.symlink_to(root/name)
        for seed in (11,22,33):
            base.fit(out,None,ds,spec,seed,False,model_type=Head)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("source",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    for k in ("dino","inertia"):fit(a.root,a.source,k)
    base.write_json(a.root/"camera_fits_complete.json",dict(models=12,protocol=hashlib.sha256((a.root/"camera_protocol.json").read_bytes()).hexdigest()))
