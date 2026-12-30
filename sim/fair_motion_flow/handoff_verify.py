"""Verify the causal motor exchange and its exact issued controls and teacher labels."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def check(root):
    result=defaultdict(lambda:dict(n=0,reached=0,exact_physics=0,exact_inputs=0,gained=0,lost=0,both=0,neither=0,
                                    prefix_steps=0))
    outcomes=defaultdict(lambda:dict(n=0,goals=0,steps=0,calls=0,training_shadow=0))
    fields={}
    for path in sorted((root/"source").glob("*.npz")):
        with np.load(path) as z:
            c=json.loads(str(z["case"]));branch=str(z["branch"])
            a,q,sig,owner,cuts=z["a"],z["q"],z["signatures"],z["owners"],z["starts"]
            n=len(a);idx=np.searchsorted(cuts,np.arange(n),side="right")-1
            assert idx.min()==0 and len(q)==n+1==len(sig) and np.array_equal(a,z["plans"][idx,np.arange(n)-cuts[idx]])
            if "_" in branch:assert np.array_equal(z["label_t"],np.arange(0,n,4))
            for j,t in enumerate(cuts):
                if owner[t]=="teacher" and t in z["label_t"]:
                    k=np.searchsorted(z["label_t"],t)
                    assert np.array_equal(z["plans"][j,:10],z["labels"][k])
            key=c["split"]+"/"+branch;r=outcomes[key]
            r["n"]+=1;r["goals"]+=int(z["success"]);r["steps"]+=n;r["calls"]+=len(cuts);r["training_shadow"]+=int(z["shadow"])
            fields[c["id"],branch]=(int(z["success"]),a[:64],q[:65],sig[:65],tuple(z["initial"]),n,c["split"])
    for (case,branch),v in fields.items():
        if "_" not in branch:continue
        if (case,branch.split("_")[0]) not in fields:continue
        pure=fields[case,branch.split("_")[0]];k=min(64,v[5],pure[5])
        r=result[v[-1]+"/"+branch];r["n"]+=1;r["prefix_steps"]+=k
        reached=k==64 and min(v[5],pure[5])>64;r["reached"]+=int(reached)
        exact=v[4][0]==pure[4][0] and np.array_equal(v[1][:k],pure[1][:k]) and np.array_equal(v[2][:k+1],pure[2][:k+1])
        inputs=exact and v[4]==pure[4] and np.array_equal(v[3][:k+1],pure[3][:k+1])
        r["exact_physics"]+=int(exact);r["exact_inputs"]+=int(inputs)
        if inputs and reached:r[{(1,0):"gained",(0,1):"lost",(1,1):"both",(0,0):"neither"}[v[0],pure[0]]]+=1
    rec=dict(groups=dict(result),raw=dict(outcomes),source_files=len(fields))
    (root/"handoff_audit.json").write_text(json.dumps(rec,indent=2)+"\n")
    return rec

if __name__=="__main__":
    import sys
    print(check(Path(sys.argv[1])))

