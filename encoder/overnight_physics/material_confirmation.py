"""New physical surface measurements for comparing identical field losses with a frozen or trainable camera."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from material_model import VisualTail,Transport
from material_cache import store
from material_audit import sample
from streams import FrameReader,write,digest,wait

def stage(root):
    tmp=root/"material_confirmation";base=root/"results/material/confirmation";base.mkdir(exist_ok=True);(tmp/"results").mkdir(exist_ok=True,parents=True)
    for p,t in ((tmp/"results/material",base),(tmp/"source",root/"source")):
        if not p.is_symlink():p.symlink_to(t)
    return tmp,base

def register(root):
    tmp,base=stage(root);split=json.loads((root/"core/previous_split.json").read_text());source=set(split["source_ids"]);design=json.loads((root/"source/compact/design.json").read_text())["splits"]
    episodes=[r for r in design["train"] if r["task"] in source];rng=np.random.default_rng(483710)
    roster=[("10",i) for i in range(10)]+[("90",i) for i in (1,7,13,19,25,31,37,43,49,55,61,67,73,79,85,89)]
    rows=[]
    for suite,t in roster:
        for init in [23,35]:
            ref=episodes[int(rng.integers(len(episodes)))];rel="source/compact/episodes/"+ref["file"]
            with np.load(root/rel) as f:a=f["a"]
            n=min(len(a)-1,230);centers=set(np.linspace(8,n-8,12).astype(int).tolist())
            switches=np.flatnonzero((a[1:,-1]>=0)!=(a[:-1,-1]>=0))+1
            for k in switches[(switches>=12)&(switches<=n-16)][:3]:centers.update([int(k)-3,int(k),int(k)+5])
            key=f"confirm_{suite}_{t:02}_{init:02}";rows.append(dict(key=key,suite=suite,task=t,init=init,part="newtask",tape=rel,source_sha=digest(root/rel),task_group=f"{suite}/{t}",sample_reference=sorted(centers),length=n,origin="purely source-selected action tape physically run on fresh starting configuration; no future controls or scene geometry available to encoder"))
    f=base/"protocol.json";record=dict(rows=rows,splits="Ten LIBERO-10 plus sixteen LIBERO-90 instructions; two new starts each; no LIBERO-90 material targets or examples trained. No task success required or claimed.",primary="mean native moving-region backward EPE at eight controls, clustered by instruction; compare fixed original frozen+image, fine-tuned+image, frozen+measured and fine-tuned+measured; positive term from a trained camera requires improved EPE over frozen+identical measured supervision. Future original feature error, static error, physical/contact strata secondary. All three seed checkpoints fixed by source calibration.",roster_reason="New prospective confirmation after earlier material EPE improvement and the attribution concern. Physical images and outcomes from these states were unseen when the roster was fixed.")
    if f.exists():assert json.loads(f.read_text())==record
    else:
        assert not (tmp/"material_data").exists();write(f,record)

def cache(root):
    tmp,base=stage(root);rows=json.loads((base/"protocol.json").read_text())["rows"];reader=FrameReader(root);tail=VisualTail(reader).eval();work=Path("/tmp/nightcam_confirm");work.mkdir(exist_ok=True);receipts={}
    for r in rows:
        src=tmp/"material_data"/(r["key"]+".npz");wait(src);folder=work/r["key"]
        if not (folder/"labels.npz").exists():
            with np.load(src) as d:
                rgb=d["rgb"];aux=store(np.concatenate([rgb,d["rgb_opt"]]),reader,tail,folder)
                np.savez(folder/"labels.npz",**aux,**{k:d[k] for k in ("ticks","opt_ticks","pair","backward","valid_backward","q","action","contact","photometric","opt_px")})
        receipts[r["key"]]=digest(src)
    write(base/"cache.json",dict(sha=receipts,source=digest(base/"protocol.json")))

@torch.inference_mode()
def evaluate(root):
    tmp,base=stage(root);main=root/"results/material";wait(main/"attribution/source_lock.json");wait(main/"frozen.json");wait(base/"cache.json")
    source=main/"models";attr=main/"attribution/models";reader=FrameReader(root)
    view=VisualTail(reader);original={k:q.clone() for k,q in view.state_dict().items()};rows=json.loads((base/"protocol.json").read_text())["rows"]
    methods=["frozen","fixed_address","image_transport","measured_transport","frozen_measured"];files={}
    for s in (11,22,33):
        for m in methods:
            key=f"{m}_{s}";dest=base/(key+".npz")
            if dest.exists():files[key]=digest(dest);continue
            ck=torch.load((attr if m=="frozen_measured" else source)/(key+".pt"),weights_only=True,map_location="cuda");view.load_state_dict(original if m=="frozen_measured" else ck["vision"]);pred=Transport().cuda().eval();pred.load_state_dict(ck["transport"]);vals={}
            for r in rows:
                folder=Path("/tmp/nightcam_confirm")/r["key"]
                with np.load(folder/"labels.npz") as f:a={k:f[k] for k in f.files}
                a.update(h=np.load(folder/"hidden.npy",mmap_mode="r"),kind="surface",index={int(t):i for i,t in enumerate(a["ticks"])},opt={int(t):i+len(a["ticks"]) for i,t in enumerate(a["opt_ticks"])})
                mask=a["valid_backward"];a["delta"]=(a["backward"].astype(float)*mask[...,None]).sum(-2)/np.maximum(1,mask.sum(-1,keepdims=True));a["weight"]=mask.mean(-1);a["motion"]=a["weight"]*(np.linalg.norm(a["delta"],axis=-1)>.35)
                v=sample(a,view,pred,"measured_transport" if m=="frozen_measured" else m)
                for k,q in v["stats"].items():vals[r["key"]+"_"+k]=q
            np.savez_compressed(dest,**vals);files[key]=digest(dest);print("fresh surface test",key,flush=True)
    write(base/"complete.json",dict(files=files,source=digest(base/"protocol.json"),original=digest(main/"frozen.json"),attribution=digest(main/"attribution/source_lock.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","cache","evaluate"]);a=p.parse_args();torch.set_num_threads(1);{"register":register,"cache":cache,"evaluate":evaluate}[a.mode](a.root)
