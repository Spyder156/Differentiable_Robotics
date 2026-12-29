"""Compare the turn of scene pixels and visual tokens under matched optical sampling."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from score import bends


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def measures(x, xyz, times):
    x = x.reshape(len(x), -1)
    idx = np.arange(8, len(x)-8)
    idx = idx[np.isclose(times[idx+8]-times[idx-8], .032, atol=1e-8, rtol=0)]
    mask = np.ones(len(idx), bool)
    steps = (1,2,4,8)
    for h in steps:
        angle, valid, left, right = bends(xyz, idx, h)
        mask &= valid & (angle < 10) & (np.minimum(left,right) / (.002*h) > .040)
    out = {}
    for h in steps:
        angle, valid, left, right = bends(x, idx, h)
        eligible = mask & valid
        out[str(h)] = dict(centers=int(mask.sum()), defined=int(eligible.sum()),
                           mean_angle=float(angle[eligible].mean()) if eligible.any() else None,
                           rms_step=float(np.sqrt(np.mean((left[eligible]**2+right[eligible]**2)/(2*x.shape[1])))) if eligible.any() else None)
    return out


@torch.inference_mode()
def run(root):
    sys.path.insert(0, str(root.parent/"inputs"))
    from grasp_state import Features
    out = root/"render_scale"
    spec = json.loads((out/"protocol.json").read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==spec["scoring_code"]
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    mu = torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    sd = torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    rng = np.random.default_rng(9017)
    glob = rng.normal(size=(768,256)).astype("f")/16
    spatial = rng.normal(size=(768,128)).astype("f")/np.sqrt(np.float32(128))
    records = {}
    routes = ["native", "f256", "f448", "f896", "rounded448", "rounded896"]
    for arm in ("pixels","dino","ordered","static"):
        net = None
        if arm != "pixels":
            net = Features() if arm=="dino" else Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json")
            net.eval().cuda()
        for name in spec["cases"]:
            dest = out/f"score_{arm}_{name}.json"
            if dest.is_file():
                records.setdefault(name,{}).update(json.loads(dest.read_text()))
                continue
            rec = {}
            with np.load(out/(name+".npz")) as cap:
                assert cap["exact_solver"] and cap["exact_native"]
                xyz,times = cap["xyz"],cap["seconds"]
                for route in routes:
                    key = route.replace("rounded","f")
                    rgb = cap[key].astype("f")
                    if route.startswith("rounded"):
                        rgb = np.rint(rgb)
                    if arm == "pixels":
                        rec[arm+"/"+route] = measures(rgb,xyz,times)
                        continue
                    chunks = []
                    for start in range(0,len(rgb),8):
                        part = rgb[start:start+8]
                        n = len(part)
                        if n < 8:
                            part = np.concatenate([part,np.repeat(part[-1:],8-n,axis=0)])
                        x = torch.from_numpy(part).permute(0,3,1,2).contiguous().cuda()/255
                        chunks.append(net((x-mu)/sd)[:n].float().cpu().numpy())
                    z = np.concatenate(chunks)
                    rec[arm+"/"+route] = measures(z,xyz,times)
                    if arm=="dino":
                        patch=z.reshape(len(z),17,768)
                        reduced=np.concatenate([patch[:,0]@glob,(patch[:,1:]@spatial).reshape(len(z),-1)],axis=1)
                        rec["dino2304/"+route]=measures(reduced,xyz,times)
            write(dest,rec)
            records.setdefault(name,{}).update(rec)
            print(arm,name,flush=True)
        del net
        torch.cuda.empty_cache()
    totals = defaultdict(dict)
    for label in next(iter(records.values())):
        for step in ("1","2","4","8"):
            cases = [r[label][step] for r in records.values()]
            means = [r["mean_angle"] for r in cases if r["mean_angle"] is not None]
            totals[label][step]=dict(cases=len(means),centers=sum(r["centers"] for r in cases),defined=sum(r["defined"] for r in cases),angle=float(np.mean(means)) if means else None)
    pairs = {}
    for arm in ("pixels","dino","dino2304","ordered","static"):
        for l,r in (("f896","f256"),("f448","f256"),("f896","f448"),("rounded896","f896"),("native","f256")):
            for h in ("1","2","4","8"):
                v=[]
                for case in records.values():
                    a,b=[case[arm+"/"+z][h]["mean_angle"] for z in (l,r)]
                    if a is not None and b is not None:
                        v.append(a-b)
                if v:
                    bs=np.random.default_rng(349).choice(v,(10000,len(v))).mean(1)
                    pairs[f"{arm}/{l}-{r}/{h}"]=dict(tasks=len(v),mean_delta=float(np.mean(v)),interval=np.quantile(bs,[.025,.975]).tolist(),individual=v)
    write(out/"scores.json",dict(registered_cases=spec["cases"],summaries=totals,contrasts=pairs,per_case=records))
    print(json.dumps({k:v["1"] for k,v in totals.items() if k in ("dino/f256","dino/f896","ordered/f896","ordered/f256","static/f896","static/f256")}),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
