"""Distill successful exercised correction suffixes into a token within one ACT."""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from intention import Intention

def read(stream,base,lang):
    traces=[];all_mem=[];all_a=[];all_q=[];all_prev=[];all_t=[];offset=0
    with tarfile.open(fileobj=stream,mode="r|*")as tar:
        for item in tar:
            if not item.isfile():continue
            data=tar.extractfile(item).read()
            with np.load(io.BytesIO(data))as f:
                arm=str(f["arm"]);assert arm in ("early_retry","late_retry") and bool(f["success"])
                event=int(f["fork"]);assert event>=0
                z=torch.tensor(f["z"],device="cuda");q=torch.tensor(f["q"],device="cuda")
                prev=torch.tensor(f["prev"],device="cuda");ticks=torch.tensor(f["ticks"],device="cuda",dtype=torch.long)
                a=f["a"].astype("f");eid=str(f["id"]);idx=int(f["task_index"])
                assert int(eid.split("_i")[1].split("_")[0])in(31,28)
            n=len(q);positions=torch.arange(event,n,device="cuda");m=[]
            for t in positions.split(48):
                ix=(t[:,None]+torch.arange(-11,1,device="cuda")).clamp_min(0)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    mem=base.mix(z[ix].float(),q[ix],prev[ix],ticks[ix],lang[idx][None].expand(len(t),-1))
                m.append(mem.half())
            mm=torch.cat(m);all_mem.append(mm);all_a.append(torch.tensor(a[event:],device="cuda"))
            all_q.append(q[event:]);all_prev.append(prev[event:]);all_t.append(ticks[event:])
            diff=np.abs(np.diff(a[event:],axis=0));change=np.r_[0,(np.mean(diff[:,:6],axis=-1)>.12)|(diff[:,6]>.5)].astype(bool)
            transitions=np.flatnonzero(change);window=np.unique(np.clip(transitions[:,None]+np.arange(-7,5),0,n-event-1)) if len(transitions) else np.arange(n-event)
            traces.append(dict(id=eid,arm=arm,lo=offset,hi=offset+n-event,change=(window+offset),sha=hashlib.sha256(data).hexdigest()))
            offset+=n-event
    return traces,tuple(torch.cat(v)for v in (all_mem,all_a,all_q,all_prev,all_t))

def schedule(traces,batch,updates,seed):
    rng=np.random.default_rng(seed);result=np.empty((updates,batch,3),int)
    for step in range(updates):
        for j,row in enumerate(rng.integers(0,len(traces),batch)):
            r=traces[row];lo,hi=r["lo"],r["hi"];category=j%3
            t=rng.integers(lo,min(hi,lo+22)) if category==0 else rng.integers(lo,hi) if category==1 else rng.choice(r["change"])
            result[step,j]=[t,lo,hi-1]
    return result

def run(args):
    root=args.root;sys.path.insert(0,str(root/"actor"));from native import read_actor
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.16)
    torch.manual_seed(11);torch.cuda.manual_seed_all(11)
    base=read_actor(root/"bidi_11.pt").eval().requires_grad_(False)
    with np.load(root/"inputs/text_clip.npz")as f:lang=torch.tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    traces,(mem,actions,qs,prev,ticks)=read(sys.stdin.buffer,base,lang)
    assert traces;draw=schedule(traces,48,2600,12855)
    model=Intention().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.0004)
    horizon=torch.arange(20,device="cuda")
    trace=[];start=time.monotonic()
    for step,indices in enumerate(draw,1):
        batch,t0,end=torch.as_tensor(indices,device="cuda").T
        ij=batch[:,None]+horizon;valid=(ij<=end[:,None]).float();ij=ij.minimum(end[:,None]);desired=actions[ij]
        elapsed=ticks[batch]-ticks[t0]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred,hand=model(base,mem[batch],mem[t0,-1],qs[batch],qs[t0],prev[batch],elapsed)
        actual=pred.float()*base.astd+base.am
        arm=F.smooth_l1_loss(pred.float()[...,:6],((desired-base.am)/base.astd)[...,:6],beta=.3,reduction="none").mean(-1)
        grip=F.binary_cross_entropy_with_logits(actual[...,6]*3,(desired[...,6]>0).float(),reduction="none")
        hand_target=(qs[(ij+1).minimum(end[:,None]),:3]-qs[batch,None,:3])*25
        hand_loss=(hand.float()-hand_target).abs().mean(-1)
        weights=valid*(1+.4*(horizon<10))
        cost=((arm+.35*grip+.18*hand_loss)*weights).sum()/weights.sum()
        opt.zero_grad(set_to_none=True);cost.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.2);opt.step()
        if step in (1,100,500,1000,1800,2600):
            trace.append(dict(step=step,loss=float(cost),arm=float((arm*weights).sum()/weights.sum()),jaw=float((grip*weights).sum()/weights.sum())))
            print(trace[-1],file=sys.stderr,flush=True)
    out=root/"option";out.mkdir(exist_ok=True)
    ck=dict(width=192,state={k:v.detach().cpu()for k,v in model.state_dict().items()})
    tmp=out/"option11.part";torch.save(ck,tmp);tmp.replace(out/"option11.pt")
    values=dict(steps=2600,batch=48,seed=11,success_suffixes=len(traces),distinct_starts=len({r["id"]for r in traces}),
        dataset=[{k:v for k,v in d.items()if k!="change"}for d in traces],applied_transitions=len(actions),
        params=sum(p.numel()for p in model.parameters()),seconds=time.monotonic()-start,trace=trace,
        schedule_sha256=hashlib.sha256(draw.tobytes()).hexdigest(),weights=hashlib.sha256((out/"option11.pt").read_bytes()).hexdigest(),
        max_reserved=torch.cuda.max_memory_reserved())
    (out/"option11.json").write_text(json.dumps(values,indent=2)+"\n")
    print("option frozen",values["weights"],file=sys.stderr,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);run(p.parse_args())
