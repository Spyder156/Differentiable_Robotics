"""Verify the transferred capable motor at fixed10 on two original full native tapes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

FILES=("object_t03_i31_dual_11.npz","10_t00_i14_dual_11.npz")


def prepare(native, output):
    arrays={}
    for i, name in enumerate(FILES):
        source=native/name
        with np.load(source) as f:
            for k in ("a","z","q","launch","proposal","task_index","checkpoint"):
                arrays[f"{i}_{k}"]=f[k]
        arrays[f"{i}_source_sha"]=hashlib.sha256(source.read_bytes()).hexdigest()
    np.savez_compressed(output,**arrays)


def verify(path,root,out):
    import torch
    from capable import CapablePolicy
    from native import read_actor
    from model import ActorPolicy
    torch.set_float32_matmul_precision("highest")
    gate=ActorPolicy.load(root/"models/fixed_11.pt").model
    motor=read_actor(root/"models/strong_actor.pt")
    with np.load(root/"inputs/text_clip.npz") as f:
        text=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
    rows=[]
    with np.load(path) as f:
        for i,name in enumerate(FILES):
            get=lambda k: f[f"{i}_{k}"]
            control=CapablePolicy(gate,motor)
            prev=np.zeros(7,"f");plans=[];actions=[];launch=[]
            for t,(z,q,a) in enumerate(zip(get("z"),get("q"),get("a"))):
                z=z.reshape(17,64)
                act,info=control.step(z[:,:32],z[:,32:],q,prev,text[int(get("task_index"))],t)
                if info["start"]:plans.append(info["proposal"]);launch.append(t)
                actions.append(act);prev=a
            amax=float(np.max(np.abs(actions-get("a"))))
            pmax=float(np.max(np.abs(plans-get("proposal"))))
            assert np.array_equal(launch,get("launch"))
            rows.append(dict(source=name,source_sha=str(get("source_sha")),steps=len(actions),launches=len(launch),
                             max_applied_diff=amax,max_plan_diff=pmax,actions_exact=bool(amax==0),proposals_exact=bool(pmax==0)))
    out.write_text(json.dumps(rows,indent=2)+"\n")
    print(rows)
    assert all(r["actions_exact"] and r["proposals_exact"] for r in rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","verify"))
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--root",type=Path)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.path,a.output)
    else:verify(a.path,a.root,a.output)
