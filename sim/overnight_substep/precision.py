"""Decompose precision loss at the native 50 ms planning cadence on the sealed films."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from score import bends


STEPS=(1,8,25,50)
ARMS=("ordered","static")
NAMES=("fp32","fp32_store_fp16","fp32_store_bf16","bf16_compute","fp16_compute","bf16_trunk_fp32_readout")


def register(root):
    design=dict(primary="At the 50 ms native cadence, compare full inference with deployed bfloat16 on the original sixteen matched solver tapes. Measure the angle between their full-dimensional signed displacements and the turn along each path. The 2 ms result was known before registering this follow-up.",
        secondary="Separate storage rounding from computation inside the network. Compare fp16 compute and bfloat16 trunk with fp32 region pooling and heads. Also report at 2, 16 and 100 ms.",
        source=hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        steps=STEPS,arms=ARMS,methods=NAMES,
        masks="Match all methods at each cadence. Report all instants and hand speed above 40 mm/s with hand turning below 10 degrees on both sides of that cadence. Different cadences have separate denominators.")
    path=root/"precision";path.mkdir(exist_ok=True);dest=path/"protocol.json";text=json.dumps(design,indent=2)
    if dest.exists():assert dest.read_text()==text
    else:dest.write_text(text)


@torch.inference_mode()
def encode_extra(net,rgb):
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    chunks={k:[] for k in NAMES[-2:]}
    for start in range(0,len(rgb),8):
        block=rgb[start:start+8];n=len(block);batch=np.concatenate([block,np.repeat(block[-1:],8-n,axis=0)])
        x=torch.tensor(batch,device="cuda").permute(0,3,1,2).contiguous().float()/255;x=(x-mu)/sd
        with torch.autocast("cuda",dtype=torch.float16):
            f16=net(x)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=net.backbone(pixel_values=x).last_hidden_state
        z=z.float();patch=F.adaptive_avg_pool2d(z[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4)
        patch=patch.permute(0,2,3,1).reshape(-1,16,768)
        high_head=torch.cat([net.cls(z[:,0]),net.grid(patch).flatten(1)],1)
        chunks["fp16_compute"].append(f16[:n].half().cpu().numpy())
        chunks["bf16_trunk_fp32_readout"].append(high_head[:n].cpu().numpy())
    return {k:np.concatenate(v) for k,v in chunks.items()}


def run(root):
    sys.path.insert(0,str(root.parent/"inputs"))
    from grasp_state import Features
    torch.set_float32_matmul_precision("highest");register(root)
    roster=json.loads((root/"protocol.json").read_text())["cases"]
    folder=root/"precision";data={};checks={}
    for arm in ARMS:
        net=Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json").eval().cuda()
        data[arm]={}
        for c in roster:
            case=c["id"]
            with np.load(root/"capture"/(case+".npz")) as f:xyz=f["xyz"];sec=f["seconds"];dt=float(f["solver_dt"]);rgb=f["rgb"]
            with np.load(root/"features"/arm/(case+".npz")) as d:ref=d["fp32"];deploy=d["bf16"].astype("f")
            src=folder/(arm+"_"+case+".npz")
            if not src.exists():
                obs=encode_extra(net,rgb)
                with src.with_suffix(".part").open("wb") as handle:np.savez_compressed(handle,**obs)
                src.with_suffix(".part").replace(src)
            with np.load(src) as f:new={k:f[k].astype("f") for k in f.files}
            variants=dict(fp32=ref,fp32_store_fp16=ref.astype("e").astype("f"),
                fp32_store_bf16=torch.from_numpy(ref).bfloat16().float().numpy(),bf16_compute=deploy,**new)
            rec=data[arm][case]={}
            for h in STEPS:
                mid=np.arange(h,len(sec)-h);idx=mid[np.isclose(sec[mid+h]-sec[mid-h],2*h*dt,atol=1e-8,rtol=0)]
                a,is_dir,p,n=bends(xyz,idx,h);masks={"all":np.ones(len(idx),bool),"moving_straight":is_dir&(a<10)&(np.minimum(p,n)/(dt*h)>.04)}
                dr=ref[idx+h]-ref[idx];refnorm=np.linalg.norm(dr,axis=1)
                for name,v in variants.items():
                    assert np.isfinite(v).all(),(arm,case,name)
                    angle,good,_,_=bends(v,idx,h);dv=v[idx+h]-v[idx];norm=np.linalg.norm(dv,axis=1)
                    valid=(norm>0)&(refnorm>0)
                    cos=np.clip(np.sum(dr*dv,axis=1)/np.maximum(norm*refnorm,1e-20),-1,1)
                    for group,mask in masks.items():
                        ok=mask&valid;defined=mask&good
                        rec[f"{name}/{group}/{h}"]=dict(centers=int(mask.sum()),undefined=int((mask&~good).sum()),
                            mean_turn_degrees=float(angle[defined].mean()) if defined.any() else None,
                            mean_tangent_cosine_with_fp32=float(cos[ok].mean()) if ok.any() else None,
                            signed_displacement_relative_rms_error=float(np.sqrt(np.sum((dv[ok]-dr[ok])**2)/np.sum(dr[ok]**2))) if ok.any() else None)
            checks[arm+"/"+case]=src.name
        del net;torch.cuda.empty_cache()
    summary={};contrasts={};rng=np.random.default_rng(904)
    for arm in ARMS:
        summary[arm]={};contrasts[arm]={}
        for key in data[arm][roster[0]["id"]]:
            rows=[r[key] for r in data[arm].values()]
            result={"instants":sum(v["centers"] for v in rows),"episodes":sum(v["mean_turn_degrees"] is not None for v in rows)}
            for metric in ("mean_turn_degrees","mean_tangent_cosine_with_fp32","signed_displacement_relative_rms_error"):
                v=[r[metric] for r in rows if r[metric] is not None];result[metric]=float(np.mean(v)) if v else None
            summary[arm][key]=result
            name,suffix=key.split("/",1)
            if name=="fp32":continue
            by_task={}
            for c in roster:
                r=data[arm][c["id"]];a=r[key]["mean_turn_degrees"];b=r["fp32/"+suffix]["mean_turn_degrees"]
                if a is not None and b is not None:by_task.setdefault(f"{c['suite']}/{c['task']}",[]).append(a-b)
            means=np.array([np.mean(v) for v in by_task.values()])
            if len(means):
                draws=rng.choice(means,(5000,len(means))).mean(1)
                contrasts[arm][key]=dict(tasks=len(means),delta_degrees=float(means.mean()),interval=np.quantile(draws,[.025,.975]).tolist())
    path=folder/"scores.json";tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=summary,contrasts=contrasts,by_case=data,files=checks),indent=2,allow_nan=False));tmp.replace(path)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if "--register" in sys.argv:register(root)
    else:run(root)
