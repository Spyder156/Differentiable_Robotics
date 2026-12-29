"""Test a locally estimated visual Jacobian on new 3D displacement directions."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def dump(path,data):
    t=path.with_suffix(".part");t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(path)


def evaluate(v,offset,radii):
    x=v.reshape(len(v),-1)
    record={}
    for s,r in enumerate(radii):
        start=1+s*26
        z=x[start:start+26].astype("d")-x[:1].astype("d")
        j=((z[:3]-z[3:6])/(2*r)).T
        delta=offset[start+6:start+26]
        measured=z[6:]
        predicted=delta@j.T
        mag=np.linalg.norm(measured,axis=1)
        pmag=np.linalg.norm(predicted,axis=1)
        good=(mag*pmag)>0
        singular=np.linalg.svd(j,compute_uv=False)
        decoded=measured@np.linalg.pinv(j,rcond=1e-7).T
        cosine=(measured[good]*predicted[good]).sum(1)/(mag[good]*pmag[good])
        total=np.linalg.norm(measured)
        record[str(r)]=dict(relative_error=float(np.linalg.norm(measured-predicted)/total) if total>0 else None,
            direction_cosine=float(np.mean(cosine)) if len(cosine) else None,
            pose_rms_fraction_radius=float(np.sqrt(np.mean(np.sum((decoded-delta)**2,axis=1)))/r),
            min_max_singular_ratio=float(singular[-1]/singular[0]) if singular[0]>0 else 0.,
            singular_values=singular.tolist(),defined_directions=int(good.sum()),observed_moving=int((mag>0).sum()),
            rms_feature_displacement=float(np.sqrt(np.mean(measured**2))))
    return record


@torch.inference_mode()
def run(root):
    sys.path.insert(0,str(root.parent/"inputs"));from grasp_state import Features
    o=root/"local_map";spec=json.loads((o/"protocol.json").read_text())
    assert spec["code"]["local_score.py"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.set_float32_matmul_precision("highest");torch.set_num_threads(1)
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    all_data={}
    for arm in ("pixels","dino","ordered","static"):
        net=None
        if arm!="pixels":
            net=Features() if arm=="dino" else Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json")
            net.eval().cuda()
        for name in spec["cases"]:
            for subj in ("observer","object"):
                dst=o/f"result_{arm}_{subj}_{name}.json"
                if not dst.is_file():
                    with np.load(o/f"{subj}_{name}.npz") as f:
                        assert f["restored_scene"] and f["max_pose_error"]<1e-8
                        offset=f["offsets"];rec={}
                        for route in ("native","fine"):
                            x=f[route].astype("f");assert x.shape==(105,224,224,3)
                            if arm!="pixels":
                                feats=[]
                                for i in range(0,len(x),8):
                                    val=x[i:i+8];n=len(val)
                                    if n<8:val=np.concatenate([val,np.repeat(val[-1:],8-n,axis=0)])
                                    y=torch.tensor(val,device="cuda").permute(0,3,1,2).contiguous()/255
                                    feats.append(net((y-mu)/sd)[:n].float().cpu().numpy())
                                x=np.concatenate(feats)
                            rec[route]=evaluate(x,offset,spec["radii_m"])
                    dump(dst,rec)
                all_data.setdefault(name,{})[subj+"/"+arm]=json.loads(dst.read_text())
        del net;torch.cuda.empty_cache();print(arm,flush=True)
    agg={};paired={}
    for k in next(iter(all_data.values())):
        agg[k]={}
        for route in ("native","fine"):
            agg[k][route]={}
            for r in map(str,spec["radii_m"]):
                rr=[v[k][route][r] for v in all_data.values()]
                a={}
                for m in ("relative_error","direction_cosine","pose_rms_fraction_radius","min_max_singular_ratio","defined_directions","observed_moving"):
                    vals=[q[m] for q in rr if q[m] is not None]
                    a[m]=float(np.mean(vals)) if vals else None
                    a[m+"_tasks"]=len(vals)
                agg[k][route][r]=a
    for subj in ("observer","object"):
        for route in ("native","fine"):
            for r in map(str,spec["radii_m"]):
                for l,b in (("ordered","dino"),("ordered","static"),("static","dino")):
                    diffs=[]
                    for case in all_data.values():
                        a,c=[case[subj+"/"+name][route][r]["relative_error"] for name in (l,b)]
                        if a is not None and c is not None:diffs.append(a-c)
                    if diffs:
                        boot=np.random.default_rng(822).choice(diffs,(10000,len(diffs))).mean(1)
                        paired[f"{subj}/{route}/{r}/{l}-{b}"]=dict(task_mean=float(np.mean(diffs)),between_task_interval=np.quantile(boot,[.025,.975]).tolist(),tasks=len(diffs))
    dump(o/"scores.json",dict(summary=agg,paired=paired,by_task=all_data,rendered_poses=16*105,actual_images=16*105*2))
    print({k:agg[k]["fine"]["0.0005"]["relative_error"] for k in agg},flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
