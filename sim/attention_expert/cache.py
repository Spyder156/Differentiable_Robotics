"""Cache immutable per-window inputs of the official vision backbone and flow expert."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path("/workspace/attention_expert")

def sources():
    expected=json.loads((ROOT/"source.json").read_text())
    for name,checksum in sorted(expected.items()):
        path=ROOT/"source"/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:raise ValueError(path)
        yield path

def save(path,**values):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:np.savez(f,**values)
    tmp.replace(path)

def vision():
    import torch
    from network import Camera,CameraTail
    torch.set_num_threads(2)
    cam=Camera(ROOT).cuda().eval();tail=CameraTail(cam).cuda().eval()
    dst=ROOT/"vision";dst.mkdir(exist_ok=True)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for i,p in enumerate(sources()):
            out=dst/p.name
            if out.exists():continue
            with np.load(p) as z:
                images=torch.as_tensor(z["rgb"],device="cuda")
                cells=tail(cam.prefix(images.flatten(0,2))).reshape(len(images),5,2,4,384)
                save(out,visual=cells.float().cpu().numpy().astype("f2"))
            if i%75==0:print("vision",i,p.name,flush=True)

def flow_cache():
    import jax.numpy as jnp
    from types import MethodType
    from openpi.shared.nnx_utils import module_jit
    from flow import load_policy,inputs,pack,feature
    policy=load_policy();encode=module_jit(MethodType(feature,policy._model))
    names=json.loads((ROOT/"tasks.json").read_text())
    dst=ROOT/"flow_cache";dst.mkdir(exist_ok=True)
    for i,p in enumerate(sources()):
        out=dst/p.name
        if out.exists():continue
        with np.load(p) as f:
            task=names[str(int(f["task"]))];img=f["current"];q=f["q"][:,-1];a=f["actions"]
        rows=[inputs(policy,im[0],im[1],state,task,action) for im,state,action in zip(img,q,a)]
        normalized=np.stack([d.pop("actions") for d in rows])
        if normalized.shape!=(len(q),10,32):raise ValueError(normalized.shape)
        obs=pack(rows)
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("expert:"+p.name).encode()).digest()[:8],"little"))
        hidden=[];base=[];target=[]
        for draw in range(4):
            time=(rng.beta(1.5,1,len(rows))*.999+.001).astype("f")
            noise=rng.standard_normal(normalized.shape,dtype="f")
            noisy=time[:,None,None]*noise+(1-time[:,None,None])*normalized
            h,v=encode(obs,jnp.asarray(noisy),jnp.asarray(time))
            hidden.append(np.asarray(h,dtype="f2"));base.append(np.asarray(v[...,:7]));target.append((noise-normalized)[...,:7])
        save(out,hidden=np.stack(hidden,1),base=np.stack(base,1),target=np.stack(target,1))
        if i%25==0:print("flow",i,p.name,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=["vision","flow"]);args=p.parse_args()
    (vision if args.kind=="vision" else flow_cache)()
