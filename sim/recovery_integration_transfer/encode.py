"""Encode only observed pi0.5 history on the worker hosting the original project model."""
import io
import os
from pathlib import Path
import sys
import tarfile
import numpy as np
import torch

wire=os.fdopen(os.dup(sys.stdout.fileno()),"wb")
os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
root=Path("/tmp/aktok_recovery_integration")
sys.path[:0]=[str(root/"actor"),str(root/"gates"),"/tmp/aktok_recovery_integration_model/code"]
from native import Camera,read_actor
from stream_clock import emitted,held_suffix

def encode(root):
    torch.set_num_threads(1)
    actor=read_actor(root/"bidi_11.pt")
    camera=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]))
    table={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as tar:
        for item in tar:
            if not item.isfile() or not item.name.endswith(".npz"):continue
            with np.load(io.BytesIO(tar.extractfile(item).read())) as d:
                rid=str(d["id"]);language=camera.language[camera.ids[camera.clean(str(d["language"]))]]
                all_frames=d["frames"];visible=d["visible"];q=d["q"];p=d["prev"];times=d["times"]
                plans=d["plans"];launch=d["launch"];n=len(q)
                z=np.zeros((n,2304),"f")
                for start in range(0,len(visible),8):
                    z[visible[start:start+8]]=camera.encode(all_frames[start:start+8])
            h=[];queues=[];age=[];available=[]
            for t in times:
                ok=0<=t<n;available.append(ok)
                hs=np.zeros((9,192),"f");queue=np.zeros((9,20,9),"f");elapsed=np.zeros(9,"f")
                if ok:
                    obs=np.maximum(0,np.arange(t-8,t+1));ix=np.maximum(0,obs[:,None]+np.arange(-11,1))
                    assert np.isin(ix,visible).all()
                    fast=torch.backends.mha.get_fastpath_enabled()
                    try:
                        torch.backends.mha.set_fastpath_enabled(False)
                        hs=emitted(actor,z[ix],q[ix],p[ix],ix,language).numpy()
                    finally:torch.backends.mha.set_fastpath_enabled(fast)
                    for j,k in enumerate(obs):
                        pos=np.searchsorted(launch,k,side="left")-1
                        if pos<0:continue
                        twenty=np.pad(plans[pos],((0,10),(0,0)))
                        suffix,elapsed[j]=held_suffix(twenty,launch[pos],k)
                        queue[j]=suffix*suffix[:,8:9]
                h.append(hs);queues.append(queue);age.append(elapsed)
            values=dict(ids=rid,emission=h,queue=queues,age=age,available=available,times=times,language=language.cpu().numpy())
            for name,v in values.items():table.setdefault(name,[]).append(v)
    assert len(table["ids"]) in (60,90)
    buffer=io.BytesIO();np.savez_compressed(buffer,**{k:np.stack(v) for k,v in table.items()})
    wire.write(buffer.getvalue());wire.flush()

if __name__=="__main__":encode(root)
