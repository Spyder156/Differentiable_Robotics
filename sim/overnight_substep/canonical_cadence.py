"""Cross the deployed padding correction with camera precision on the same solver films."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from score import bends


def dump(path,x):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(path)


@torch.inference_mode()
def run(root):
    sys.path.insert(0,str(root.parent/"inputs"));from grasp_state import Features
    torch.set_float32_matmul_precision("highest");out=root/"canonical_cadence";out.mkdir(exist_ok=True)
    design=dict(source=hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest(),padding=64,steps=[1,8,25,50],
        scope="Supplement motivated by the static source-feature calibration mismatch under B8. Same images as the original substep study. Compare B64 FP32, BF16 and FP16 camera computation; retain original B8 curves. Use the same per-cadence moving-hand criteria as the native cadence study.",
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());p=out/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==design
    else:dump(p,design)
    cases=json.loads((root/"protocol.json").read_text())["cases"]
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    all_stats={}
    for arm in ("ordered","static"):
        model=Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json").cuda().eval()
        rows=all_stats[arm]={}
        for c in cases:
            name=c["id"]
            with np.load(root/"capture"/(name+".npz")) as f:rgb=f["rgb"];xyz=f["xyz"];seconds=f["seconds"];dt=float(f["solver_dt"])
            target=out/(arm+"_"+name+".npz")
            if not target.exists():
                values={k:[] for k in ("fp32","bf16","fp16")}
                for start in range(0,len(rgb),64):
                    a=rgb[start:start+64];n=len(a);batch=np.concatenate([a,np.repeat(a[-1:],64-n,axis=0)])
                    x=torch.tensor(batch,device="cuda").permute(0,3,1,2).contiguous().float()/255
                    x=(x-mu)/sd
                    for k,dtype in (("fp32",torch.bfloat16),("bf16",torch.bfloat16),("fp16",torch.float16)):
                        with torch.autocast("cuda",dtype=dtype,enabled=k!="fp32"):z=model(x)[:n]
                        values[k].append((z.float() if k=="fp32" else z.half()).cpu().numpy())
                with target.with_suffix(".part").open("wb") as f:np.savez_compressed(f,**{k:np.concatenate(v) for k,v in values.items()})
                target.with_suffix(".part").replace(target)
            with np.load(target) as f:features={"B64_"+k:f[k].astype("f") for k in f.files}
            with np.load(root/"features"/arm/(name+".npz")) as f:features.update({"B8_"+k:f[k].astype("f") for k in f.files})
            rec=rows[name]={}
            for h in design["steps"]:
                idx=np.arange(h,len(seconds)-h);idx=idx[np.isclose(seconds[idx+h]-seconds[idx-h],2*h*dt,atol=1e-8,rtol=0.)]
                physical,ok,left,right=bends(xyz,idx,h);mask=ok&(physical<10)&(np.minimum(left,right)/(h*dt)>.040)
                for k,x in features.items():
                    angle,good,_,_=bends(x,idx,h);selected=angle[mask&good]
                    rec[f"{k}/{h}"]=dict(n=int(mask.sum()),defined=len(selected),angle=float(selected.mean()) if len(selected) else None)
            print(arm,name,flush=True)
        del model;torch.cuda.empty_cache()
    summary={}
    for arm,rows in all_stats.items():
        summary[arm]={}
        for key in next(iter(rows.values())):
            vals=[r[key] for r in rows.values()]
            means=[v["angle"] for v in vals if v["angle"] is not None]
            summary[arm][key]=dict(n=sum(v["n"] for v in vals),episodes=len(means),angle=float(np.mean(means)) if means else None)
    dump(out/"scores.json",dict(summary=summary,by_case=all_stats))


if __name__=="__main__":run(Path(sys.argv[1]))
