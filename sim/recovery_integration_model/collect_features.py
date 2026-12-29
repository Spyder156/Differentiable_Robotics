"""Build goal, held-plan and nine causally emitted ACT tokens from an observation-only tape."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from motor import ANCHOR,file_hash,load_actor
from stream_clock import emitted,held_suffix


def one(actor,language,d):
    z,q,prev,ticks=d["z"],d["q"],d["prev"],d["ticks"]
    n=len(z);assert z.shape==(n,2304) and np.array_equal(ticks[:n],np.arange(n))
    launch=d["launch"].astype(int);plan=d["proposal"].astype("f")
    assert len(launch)==len(plan) and plan.shape==(len(launch),20,7)
    assert (n==0 and len(launch)==0) or (len(launch)>0 and launch[0]==0 and np.all(np.diff(launch)>0))
    times=[int(d["early"]),int(d["late"])]
    h=[];active=[];age=[];available=[]
    for t in times:
        valid=t>=0 and t<n
        available.append(valid)
        if not valid:
            h.append(np.zeros((9,192),"f"));active.append(np.zeros((9,20,9),"f"));age.append(np.zeros(9,"f"));continue
        # Every token has its own independently cropped history ending at its actual observed tick.
        observed=np.maximum(0,np.arange(t-8,t+1))
        ix=np.maximum(0,observed[:,None]-np.arange(11,-1,-1))
        states=emitted(actor,z[ix],q[ix],prev[ix],ticks[ix],language)
        h.append(states.numpy())
        remaining=np.zeros((9,20,9),"f");elapsed=np.zeros(9,"f")
        for j,u in enumerate(observed):
            k=np.searchsorted(launch,u,side="left")-1
            if k<0:continue
            remaining[j],elapsed[j]=held_suffix(plan[k],launch[k],u)
        if t%10==5:assert elapsed[-1]==5,(t,elapsed[-1])
        active.append(remaining);age.append(elapsed)
    return dict(emission=np.stack(h),queue=np.stack(active),age=np.stack(age),available=np.array(available),times=np.array(times),
                language=language.cpu().numpy(),normal_launches=len(launch),native_controls=n)


def extract(root):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(.40)
    path=root/"inputs/bidi_11.pt";assert file_hash(path)==ANCHOR
    actor=load_actor(path).eval()
    with np.load(root/"inputs/text_clip.npz")as f:txt=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
    txt=torch.as_tensor(txt,device="cuda",dtype=torch.float32)
    out={};ids=[];digests=[]
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*")as archive:
        for item in archive:
            if not item.isfile():continue
            assert item.name.endswith(".npz")
            key=Path(item.name).stem.removesuffix("_carry");assert key not in ids
            payload=archive.extractfile(item).read()
            with np.load(io.BytesIO(payload))as f:
                # Only causally available modalities, decision opportunities and launches may be exported.
                d={k:f[k]for k in ("z","q","prev","ticks","launch","proposal","early","late")}
                sample=one(actor,txt[int(f["task_index"])],d)
            ids.append(key);digests.append(hashlib.sha256(payload).hexdigest())
            for k,v in sample.items():out.setdefault(k,[]).append(v)
    assert len(ids)in(60,90)
    buf=io.BytesIO();np.savez_compressed(buf,ids=ids,source_digests=digests,**{k:np.stack(v)for k,v in out.items()})
    sys.stdout.buffer.write(buf.getvalue())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();extract(a.root)
