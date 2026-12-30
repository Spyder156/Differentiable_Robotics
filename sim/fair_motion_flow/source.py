"""Load only the registered episodes and produce matched source control windows."""
import json
from pathlib import Path

import numpy as np
import torch

from model import H,L,words


class Bank:
    def __init__(self,root,device):
        rows=json.loads((root/"episodes.json").read_text())
        meta=[json.loads(line) for line in (root/"public_tasks.jsonl").read_text().splitlines()]
        self.names={r["task_index"]:r["task"] for r in meta}
        info=[]
        for row in rows:
            with np.load(root/"data"/f"ep{row['id']}.npz") as z:
                info.append((row,len(z["a"])))
        n=sum(sz for _,sz in info)
        self.rgb=torch.empty((n,2,64,64,3),device=device,dtype=torch.uint8)
        raw={k:torch.empty((n,width),device=device) for k,width in (("q",8),("a",7))}
        self.lo=torch.empty(n,dtype=torch.long,device=device)
        self.tid=torch.empty_like(self.lo)
        self.text=torch.zeros((max(self.names)+1,32),device=device,dtype=torch.long)
        for task,name in self.names.items():
            ids=words(name);self.text[task,:len(ids)]=torch.tensor(ids,device=device)
        choices={"train":[],"validation":[]}
        norm=[]
        self.val_episodes=[]
        offset=0
        for row,size in info:
            end=offset+size
            with np.load(root/"data"/f"ep{row['id']}.npz") as z:
                self.rgb[offset:end].copy_(torch.from_numpy(z["rgb"]))
                for k in raw:raw[k][offset:end].copy_(torch.from_numpy(z[k]))
            self.lo[offset:end]=offset;self.tid[offset:end]=row["task"]
            if size>H*2+2:
                choices[row["split"]].append(torch.arange(offset+H,end-H,device=device))
            if row["split"]=="train":norm.append(torch.arange(offset,end,device=device))
            else:self.val_episodes.append((offset,end,row["task"],row["id"]))
            offset=end
        self.q,self.a=raw["q"],raw["a"]
        self.eligible={s:torch.cat(v) for s,v in choices.items()}
        self.normal=torch.cat(norm)
        self.lags=torch.arange(-2*(L-1),1,2,device=device)
        self.future=torch.arange(H,device=device)
        self.device=device
        print("Public source loaded",n,len(rows),flush=True)

    def draw(self,split,b,rng):
        possible=self.eligible[split]
        return possible[torch.randint(len(possible),(b,),generator=rng,device=self.device)]

    def history(self,idx):
        t=(idx[:,None]+self.lags).maximum(self.lo[idx,None])
        prev=self.a[(t-1).maximum(self.lo[t])].clone()
        prev[t==self.lo[t]]=0
        return self.rgb[t],self.q[t],prev,self.text[self.tid[idx]]

    def h(self,model,idx):
        rgb,q,prev,text=self.history(idx)
        return model.history(model.vision(rgb),q,prev,text)

    def targets(self,idx):
        return self.a[idx[:,None]+self.future]

    def normalize(self,model):
        for key,values in (("a",self.a),("q",self.q)):
            z=values[self.normal]
            getattr(model,key+"_mean").copy_(z.mean(0))
            getattr(model,key+"_sd").copy_(z.std(0).clamp_min(.04))

