"""Test whether the wrist camera recovers controlled physical directions missing from the front view."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def dump(p,x):
    t=p.with_suffix(".part");t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)


def estimate(j,z,actual,radius,axis):
    # List every physical direction, including displacements with zero visual response.
    pred=actual@j.T
    decoded=z@np.linalg.pinv(j,rcond=1e-7).T
    err=decoded-actual
    _,s,axes=np.linalg.svd(j,full_matrices=False)
    return dict(relative_forward=float(np.linalg.norm(z-pred)/np.linalg.norm(z)) if z.any() else None,
                inverse_mm=float(1000*np.sqrt(np.mean(np.sum(err**2,1)))),
                exterior_depth_mm=float(1000*np.sqrt(np.mean((err@axis)**2))),
                min_to_max=float(s[-1]/s[0]) if s[0] else 0.,
                weakest_axis_absolute_depth_cosine=float(abs(axes[-1]@axis)) if s[0] else None,
                axis_sensitivity=s.tolist(),observed=int((np.linalg.norm(z,axis=1)>0).sum()),radius_mm=1000*radius)


@torch.inference_mode()
def run(root):
    sys.path.insert(0,str(root.parent/"inputs"));from grasp_state import Features
    out=root/"second_view";spec=json.loads((out/"protocol.json").read_text())
    assert spec["code"]["view_score.py"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.set_float32_matmul_precision("highest");torch.set_num_threads(1)
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    ii=spec["offset_indices"];records={}
    for arm in ("dino","ordered","static"):
        model=Features() if arm=="dino" else Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json")
        model.eval().cuda()
        for name in spec["cases"]:
            dest=out/f"results_{arm}_{name}.json"
            if not dest.exists():
                with np.load(out/(name+".npz")) as f:
                    front=f["front"];wrist=f["wrist"];axis=f["front_ray"];offset=f["offsets"]
                    assert len(f["state_sha"])==len(front)==len(wrist)==53
                views=[]
                for images in (front,wrist):
                    parts=[]
                    for i in range(0,len(images),8):
                        v=images[i:i+8];n=len(v)
                        if n<8:v=np.concatenate((v,np.repeat(v[-1:],8-n,axis=0)))
                        x=torch.from_numpy(v).permute(0,3,1,2).contiguous().cuda()/255
                        parts.append(model((x-mu)/sd)[:n].float().cpu().numpy())
                    views.append(np.concatenate(parts).astype("d"))
                rec={}
                for s,radius in enumerate(spec["radii_m"]):
                    k=1+26*s
                    actual=offset[k+6:k+26];measures=[]
                    for view in views:
                        dz=view[k:k+26]-view[0]
                        j=((dz[:3]-dz[3:6])/(2*radius)).T
                        measures.append((j,dz[6:]))
                    gauged=[(j/max(np.linalg.norm(j),1e-12),z/max(np.linalg.norm(j),1e-12)) for j,z in measures]
                    combined=lambda a:(np.vstack([v[0] for v in a]),np.hstack([v[1] for v in a]))
                    rec[str(radius)]={key:estimate(j,dz,actual,radius,axis) for key,(j,dz) in zip(("front","wrist","both","balanced"),[*measures,combined(measures),combined(gauged)])}
                dump(dest,rec)
            records.setdefault(arm,{})[name]=json.loads(dest.read_text())
        del model;torch.cuda.empty_cache();print(arm,flush=True)
    summary={};contrasts={}
    for arm,cases in records.items():
        for rr in map(str,spec["radii_m"]):
            for method in ("front","wrist","both","balanced"):
                ss=[r[rr][method] for r in cases.values()]
                summary[f"{arm}/{rr}/{method}"]={m:float(np.mean([x[m] for x in ss if x[m] is not None])) if any(x[m] is not None for x in ss) else None for m in ("relative_forward","inverse_mm","exterior_depth_mm","min_to_max","weakest_axis_absolute_depth_cosine","observed")}
            for other in ("wrist","both","balanced"):
                delta=np.array([r[rr][other]["inverse_mm"]-r[rr]["front"]["inverse_mm"] for r in cases.values()])
                boot=np.random.default_rng(607).choice(delta,(10000,len(delta))).mean(1)
                contrasts[f"{arm}/{rr}/{other}-front"]=dict(mean_mm=float(delta.mean()),interval_mm=np.quantile(boot,[.025,.975]).tolist(),task_deltas=delta.tolist())
    comparison={}
    for name in spec["cases"]:
        with np.load(out/(name+".npz")) as f:
            rows=f["front_differences"]
            comparison[name]=dict(identical=int(f["identical_front"]),poses=len(rows),max_rgb_difference=float(rows[:,1].max()),affected_pixels=int(rows[:,0].sum()))
    dump(out/"scores.json",dict(summary=summary,contrasts=contrasts,per_task=records,exterior_comparison=comparison,
         identical_exterior_renders=sum(row["identical"] for row in comparison.values()),paired_views=53*8,exact_physical_pairs=53*8))
    print({k:v["inverse_mm"] for k,v in summary.items() if "0.0005" in k},flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
