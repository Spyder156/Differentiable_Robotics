"""Train-only normalization and public LIBERO windows for OpenPI's native prompt encoder."""
import json
from pathlib import Path

import numpy as np
from openpi.models.tokenizer import PaligemmaTokenizer
from mini import H,P,T

ROOT=Path("/workspace/fair_openpi")


class Encoded:
    def __init__(self,norm):
        self.norm=norm
        self.tokenizer=PaligemmaTokenizer(max_len=P)

    def scaled(self,x,k):
        lo,span=(np.asarray(v,dtype=np.float32) for v in self.norm[k])
        return ((x-lo)/span*2-1).clip(-4,4)

    def prompt(self,name,q):
        return self.tokenizer.tokenize(name,q.clip(-1,1))

    def physical(self,x):
        lo,span=(np.asarray(v,dtype=np.float32) for v in self.norm["a"])
        a=((np.asarray(x)[...,:7]+1)*.5*span+lo).clip(-1,1)
        a[...,6]=np.where(a[...,6]>=0,1.,-1.)
        return a.astype(np.float32)


class Bank(Encoded):
    def __init__(self):
        roster=json.loads((ROOT/"episodes.json").read_text())
        names={x["task_index"]:x["task"] for x in map(json.loads,(ROOT/"public_tasks.jsonl").read_text().splitlines())}
        sizes=[]
        for r in roster:
            with np.load(ROOT/"data"/f"ep{r['id']}.npz") as z:sizes.append(len(z["a"]))
        total=sum(sizes)
        self.rgb=np.empty((total,2,64,64,3),dtype=np.uint8);q=np.empty((total,8),"f");a=np.empty((total,7),"f")
        self.floor=np.empty(total,"int32");self.high=np.empty(total,"int32")
        self.splits={"train":[],"validation":[]};self.val=[];start=0;self.roster=[]
        for r,n in zip(roster,sizes):
            end=start+n
            with np.load(ROOT/"data"/f"ep{r['id']}.npz") as z:
                self.rgb[start:end]=z["rgb"];q[start:end]=z["q"];a[start:end]=z["a"]
            self.floor[start:end]=start;self.high[start:end]=end-1
            self.splits[r["split"]].append(np.arange(start,end))
            self.roster.append((start,end,names[r["task"]],r["id"],r["task"],r["split"]))
            if r["split"]=="validation":self.val.append((start,end,r["task"],r["id"]))
            start=end
        self.splits={k:np.concatenate(v) for k,v in self.splits.items()}
        norm={}
        for key,array in (("q",q),("a",a)):
            lo,hi=np.quantile(array[self.splits["train"]],[.01,.99],axis=0).astype("f")
            norm[key]=[lo.tolist(),np.maximum(hi-lo,.04).tolist()]
        super().__init__(norm);(ROOT/"normalization.json").write_text(json.dumps(norm))
        self.q=self.scaled(q,"q");self.a=self.scaled(a,"a")
        self.prev=np.roll(self.a,1,axis=0);self.prev[self.floor==np.arange(total)]=self.scaled(np.zeros(7,"f"),"a")
        self.ids=np.empty((total,P),"int32");self.valid=np.empty((total,P),bool)
        cache=ROOT/"prompt_cache.npz"
        if cache.exists():
            with np.load(cache) as z:self.ids[:]=z["ids"];self.valid[:]=z["valid"]
        else:
            for lo,hi,name,_,_,_ in self.roster:
                for t in range(lo,hi):self.ids[t],self.valid[t]=self.prompt(name,self.q[t])
            with cache.with_suffix(".part").open("wb") as stream:np.savez(stream,ids=self.ids,valid=self.valid)
            cache.with_suffix(".part").replace(cache)
        self.eligible={k:v[(v-self.floor[v]>=H)&(self.high[v]-v>=H)] for k,v in self.splits.items()}

    def observation(self,idx):
        t=np.maximum(idx[:,None]+np.arange(-2*(T-1),1,2),self.floor[idx,None])
        return self.rgb[t],self.q[t],self.prev[t],self.ids[t],self.valid[t]

    def batch(self,gen,n,split="train"):
        idx=gen.choice(self.eligible[split],n);age=gen.integers(3,H,size=n,dtype=np.int32)
        both=np.r_[idx-age,idx]
        target=np.zeros((2*n,H,32),"f");target[:,:,:7]=self.a[both[:,None]+np.arange(H)]
        eps=gen.standard_normal((n,2*H,32),dtype=np.float32)
        tau=(gen.beta(1.5,1.,size=n)*.999+.001).astype("f")
        return self.observation(both),target,age,eps,tau

