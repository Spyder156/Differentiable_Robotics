"""Whole-episode splits and causal observed histories from native INERTIA demonstrations."""
from pathlib import Path
import json
import numpy as np
import torch


class Bank:
    def __init__(self,root,parts=("train","validation","unseen")):
        self.root=Path(root)
        self.design=json.loads((self.root/"data/multichunk/cache/manifest.json").read_text())["splits"]
        fields={k:[] for k in ("visual","pose","action","begin","end","task")}
        self.ranges={};self.episodes={};offset=0
        for part in parts:
            first=offset;episode_rows=[]
            for row in self.design[part]:
                with np.load(self.root/"data/encoder_v1c/features_all"/row["file"])as f:
                    z=f["trained"];q=f["state"];a=f["actions"]
                    assert int(f["task_index"])==row["task"] and z.shape==(len(a),2304)and q.shape==(len(a),8)
                    assert a.shape[1]==7 and np.isin(a[:,6],[-1.,1.]).all()
                    n=len(a)
                    for key,val in (("visual",z.astype("f2")),("pose",q.astype("f")),("action",a.astype("f")),
                                    ("begin",np.full(n,offset,"i8")),("end",np.full(n,offset+n-1,"i8")),("task",np.full(n,row["task"],"i8"))):
                        fields[key].append(val)
                    episode_rows.append((row["id"],row["task"],offset,n));offset+=n
            self.ranges[part]=(first,offset);self.episodes[part]=episode_rows
        self.fields={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in fields.items()}
        with np.load(self.root/"inputs/text_clip.npz")as f:
            x=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.tensor(x,device="cuda",dtype=torch.float32)
        self.steps=torch.arange(-64,65,device="cuda")

    def normalize(self,net):
        start,end=self.ranges["train"]
        for name,mean,sd in (("visual","vm","vs"),("pose","qm","qs"),("action","am","astd")):
            x=self.fields[name][start:end].float();getattr(net,mean).copy_(x.mean(0));getattr(net,sd).copy_(x.std(0).clamp_min(.005))

    def batch(self,t,hist,horizon):
        d=self.fields;begin=d["begin"][t,None];end=d["end"][t,None]
        ix=(t[:,None]+self.steps[65-hist:65]).maximum(begin)
        dt=ix-begin
        past=d["action"][(ix-1).clamp_min(0)]*(dt>0)[...,None]
        walk=t[:,None]+self.steps[64:64+horizon];valid=walk<=end;walk=walk.minimum(end)
        future=t[:,None]+torch.tensor((4,8,12),device=t.device);eligible=future<=end
        return (d["visual"][ix].float(),d["pose"][ix],past,dt,self.language[d["task"][t]]),d["action"][walk],d["pose"][walk],valid,d["visual"][future.minimum(end)].float(),eligible

    def held(self,part,stride=31):
        first,last=self.ranges[part]
        return torch.arange(first,last,stride,device="cuda")
