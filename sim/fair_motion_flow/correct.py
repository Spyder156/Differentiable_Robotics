"""Fine-tune matched miniature motors with or without labels from visited physical states."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Expert,H,L,words
from source import Bank
from train import calibrate,objective,record

BASE=Path("/workspace/fair_flow")
ROOT=Path("/workspace/fair_correction")
MODES=("fixed","direct","turn")


class Visited:
    def __init__(self):
        px=[];q=[];previous=[];text=[];floor=[];labels=[];rows=[]
        self.indices={"train":[],"validation":[]};total=0;count=0
        for p in sorted((ROOT/"source").glob("*.npz")):
            with np.load(p) as z:
                if str(z["branch"]) not in ("mini_teacher","teacher_mini"):continue
                case=json.loads(str(z["case"]));ids=z["label_t"];eligible=ids>=20
                n=len(z["a"])
                px.append(z["views"][:n]);q.append(z["q"][:n])
                previous.append(np.vstack([np.zeros((1,7),"f"),z["a"][:-1]]))
                tokens=words(str(z["instruction"]));sent=np.zeros(32,"int64");sent[:len(tokens)]=tokens
                text.append(np.repeat(sent[None],n,axis=0));floor.extend([total]*n)
                labels.append(z["labels"][eligible]);rows.extend((ids[eligible]+total).tolist())
                number=int(eligible.sum());self.indices[case["split"]].extend(range(count,count+number))
                count+=number;total+=n
        def tensor(a):return torch.as_tensor(a,device="cuda")
        self.rgb,self.q,self.prev,self.text,self.y=[tensor(np.concatenate(x)) for x in (px,q,previous,text,labels)]
        self.floor=tensor(floor);self.rows=tensor(rows)
        self.indices={s:tensor(v) for s,v in self.indices.items()}
        self.lags=torch.arange(-2*(L-1),1,2,device="cuda")
        print("visited states",total,"labelled",len(rows),{k:len(v) for k,v in self.indices.items()},flush=True)

    def draw(self,split,n,gen):
        inds=self.indices[split]
        id=inds[torch.randint(len(inds),(n,),generator=gen,device="cuda")]
        return self.rows[id],self.y[id]

    def h(self,m,idx):
        t=(idx[:,None]+self.lags).maximum(self.floor[idx,None])
        return m.history(m.vision(self.rgb[t]),self.q[t],self.prev[t],self.text[idx])


def tail_loss(m,h,age,y,eps,tau,center):
    old,new=h.chunk(2);n=len(age);r=torch.arange(n,device="cuda");k=torch.arange(H,device="cuda")
    n0=eps[:,:H];n1=eps[r[:,None],age[:,None]+k]
    gt=(y-m.a_mean)/m.a_sd
    noise=n1.clone();t=tau[:,None,None]
    noise[:,:10]=n1[:,:10]*(1-t)+gt*t
    pred=m.velocity(noise,tau,new[:,-1])
    flow=(pred[:,:10]-gt+n1[:,:10]).square().mean()
    both=m.forecast(h[:,-1],torch.cat((n0,n1)),2)
    proposed,fresh=both.chunk(2)
    offsets=age[:,None]+k[:4];valid=offsets<H
    held=proposed[r[:,None],offsets.clamp_max(H-1)]
    def physical_error(guess):
        error=F.smooth_l1_loss(guess,gt[:,:4],beta=.4,reduction="none")
        return ((error[...,:6].mean(-1)+.35*error[...,6])*valid).sum(-1)/valid.sum(-1)
    e0,e1=physical_error(held),physical_error(fresh[:,:4])
    adv=(e0-e1).detach()
    if m.mode=="fixed":prob=(age>=10).float();gate=flow.new_zeros(())
    else:
        logit=m.score(new,m.physical(proposed.detach()),age,old[:,-1]);prob=logit.sigmoid()
        gate=F.binary_cross_entropy_with_logits(logit,((adv-center[age]).clamp(-2,2)/.12).sigmoid())
    return flow+.35*((1-prob)*e0+prob*e1).mean()+.3*gate,adv


def fit(m,bank,visited,mode,arm):
    seed=11;step=13200
    folder=ROOT/arm/"runs"/(mode+"_11");folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/f"step{step}.json"
    if receipt.exists():return
    parent=BASE/"runs"/(mode+"_11")/"step9600.pt"
    m.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True)["weights"])
    m.train();optim=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.015)
    gen=torch.Generator(device="cuda").manual_seed(63401)
    source_gen=torch.Generator(device="cuda").manual_seed(63452)
    center=torch.zeros(H,device="cuda");clock=time.monotonic()
    for update in range(1,3601):
        idx=bank.draw("train",16,gen)
        age=torch.randint(3,H,(32,),generator=gen,device="cuda")
        eps=torch.randn(32,H*2,7,generator=gen,device="cuda");tau=torch.rand(32,generator=gen,device="cuda")*.998+.001
        with torch.autocast("cuda",dtype=torch.bfloat16):
            base,_,first=objective(m,bank,idx,age[:16],eps[:16],tau[:16],center,True)
            if arm=="visited":
                point,y=visited.draw("train",16,source_gen)
                h=visited.h(m,torch.cat((point-age[16:],point)))
            else:
                point=bank.draw("train",16,source_gen);y=bank.targets(point)[:,:10]
                h=bank.h(m,torch.cat((point-age[16:],point)))
            fresh,second=tail_loss(m,h,age[16:],y,eps[16:],tau[16:],center)
            loss=.5*(base+fresh)
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);optim.step()
        with torch.no_grad():
            d=torch.cat((first,second)).float();n=torch.bincount(age,minlength=H)
            mean=torch.zeros_like(center).scatter_add_(0,age,d)/n.clamp_min(1)
            center.copy_(torch.where(n>0,center*.98+mean*.02,center))
        if update%600==0:print(arm,mode,update,float(loss.detach()),flush=True)
    m.eval()
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        cal=calibrate(m,bank,seed);errors={}
        for kind in ("expert_at_visited","original_demo"):
            ev=torch.Generator(device="cuda").manual_seed(63488);vals=[]
            for _ in range(32):
                if kind=="expert_at_visited":
                    ids,y=visited.draw("validation",48,ev);h=visited.h(m,ids)
                else:
                    ids=bank.draw("validation",48,ev);y=bank.targets(ids)[:,:10];h=bank.h(m,ids)
                noise=torch.randn(len(ids),H,7,generator=ev,device="cuda")
                a=m.physical(m.forecast(h[:,-1],noise,4))[:,:10]
                vals.append([float((a[...,:6]-y[...,:6]).abs().mean()),float(((a[...,6]>=0)==(y[...,6]>=0)).float().mean())])
            errors[kind]=np.mean(vals,axis=0).tolist()
    path=folder/f"step{step}.pt";tmp=path.with_suffix(".part")
    torch.save(dict(weights=m.state_dict(),mode=mode,seed=seed,step=step),tmp);tmp.replace(path)
    record(receipt,dict(arm=arm,mode=mode,parent_sha=hashlib.sha256(parent.read_bytes()).hexdigest(),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),calibration=cal,validation=errors,
                        updates=3600,seconds=time.monotonic()-clock,half_batch=16))


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    b=Bank(BASE,"cuda");v=Visited()
    for mode in MODES:
        for arm in ("demo","visited"):
            torch.manual_seed(11);fit(Expert(mode).cuda(),b,v,mode,arm)
    (ROOT/"fit.complete").touch()


if __name__=="__main__":main()

