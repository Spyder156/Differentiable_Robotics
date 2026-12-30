"""Quantify ordered forecast revisions and actually applied jumps in matched physical rollouts."""
import json
from pathlib import Path

import numpy as np


def one(path):
    with np.load(path) as z:
        cuts=z["start"] if "start" in z else z["starts"]
        commands=z["a"] if "a" in z else z["action"]
        plans=z["plans"]
        rows=[]
        for i,t in enumerate(cuts[1:],1):
            age=t-cuts[i-1];n=min(4,plans.shape[1]-age)
            if n<1:continue
            old=plans[i-1,age:age+n];new=plans[i,:n]
            rows.append([float(abs(old[:,:6]-new[:,:6]).mean()),float(((old[:,6]>0)!=(new[:,6]>0)).mean()),
                         float(np.linalg.norm(commands[t,:3]-commands[t-1,:3]))])
        return np.asarray(rows).reshape(-1,3),int(z["success"]),len(commands),len(cuts)


def compare(left,right,files):
    stores={k:[] for k in ("new","original")};outcomes={k:[0,0,0] for k in stores}
    n=0
    for f in sorted(files):
        p,q=left/f,right/f
        if not q.exists():continue
        n+=1
        for k,path in (("new",p),("original",q)):
            x,g,steps,calls=one(path);stores[k].append(x)
            acc=outcomes[k];acc[0]+=g;acc[1]+=steps;acc[2]+=calls
    if not n:return None
    summary={}
    for k,arrays in stores.items():
        values=np.concatenate(arrays)
        summary[k]=dict(goals=outcomes[k][0],steps=outcomes[k][1],calls=outcomes[k][2],revisions=len(values),
                        mean=values.mean(0).tolist() if len(values) else None,
                        median=np.median(values,axis=0).tolist() if len(values) else None)
    return dict(n=n,arms=summary)


def main(root):
    out={}
    for mode in ("fixed_live","turn_live","direct_live","turn_at10","turn_donor","direct_donor"):
        a=root/"overlap/native/step9600_seed11";b=root/"flow/native/step9600_seed11"
        for prefix,marker in (("nominal","_nominal_"),("shift","_y")):
            files=[p.name for p in a.glob("*_"+mode+".npz") if marker in p.name]
            out[f"flow/{prefix}/{mode}"]=compare(a,b,files)
    a=root/"overlap_reference/trials";b=root/"reference/trials"
    for dt in (8,10):
        for prefix,marker in (("nominal","_nominal_"),("shift","_y")):
            files=[p.name for p in a.glob(f"*_fixed{dt}_draw11.npz") if marker in p.name]
            out[f"pi05/{prefix}/fixed{dt}"]=compare(a,b,files)
    result=dict(columns=["mean absolute six-axis forecast revision over up to four genuinely overlapping commands",
                         "fraction gripper sign changes across overlapping forecast","applied xyz command jump at renewal"],
                note="Conditional on an actually overlapping renewal. Differences in how often a clock triggers affect this summary. Whole goals are tested independently.",
                panels=out)
    (root/"overview/overlap_changes.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))

