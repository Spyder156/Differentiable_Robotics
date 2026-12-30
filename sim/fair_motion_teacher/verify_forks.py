"""Pair physical futures and expose targets only after validating the shared observation."""
import json
from pathlib import Path

import numpy as np


def audit(root):
    data=root/"source"
    rows=[]
    for case in json.loads((root/"roster.json").read_text()):
        prefix=data/case["id"]
        paths=[prefix.with_name(prefix.name+"_"+arm+".npz") for arm in ("now","wait")]
        if not all(p.exists() for p in paths):continue
        with np.load(paths[0]) as early,np.load(paths[1]) as late:
            t=int(early["candidate"]);k=min(t,len(early["a"]),len(late["a"]))
            assert int(late["candidate"])==t
            checks={name:np.array_equal(early[name][:limit],late[name][:limit]) for name,limit in
                    (("q",k+1),("signatures",k+1),("command",k),("a",k))}
            checks["initial"]=np.array_equal(early["initial"],late["initial"])
            reached=bool(early["reached"] and late["reached"])
            row=dict(**case,checks=checks,reached=reached,strict=bool(reached and all(checks.values())),
                     goals=[int(early["success"]),int(late["success"])],
                     steps=[int(early["steps"]),int(late["steps"])],candidate=t)
            if reached:
                assert t in early["starts"] and t not in late["starts"]
                for z in (early,late):
                    cuts=z["starts"];idx=np.searchsorted(cuts,np.arange(len(z["a"])),side="right")-1
                    assert np.array_equal(z["command"],z["plans"][idx,np.arange(len(idx))-cuts[idx]])
                obs=prefix.with_name(prefix.name+"_observation.npz")
                with np.load(obs) as snap:
                    assert int(snap["age"])==case["age"]
                    assert np.array_equal(snap["plan"],early["plans"][np.where(early["starts"]==case["origin"])[0][0]])
            rows.append(row)
    partitions={}
    for split in ("train","validation"):
        for stratum in ("all","clean","jaw","push"):
            subset=[r for r in rows if r["split"]==split and (stratum=="all" or r["stratum"]==stratum)]
            good=[r for r in subset if r["strict"]]
            partitions[split+"/"+stratum]=dict(enrolled=len(subset),eligible=len(good),
                    now_only=sum(r["goals"]==[1,0] for r in good),wait_only=sum(r["goals"]==[0,1] for r in good),
                    both=sum(r["goals"]==[1,1] for r in good),neither=sum(r["goals"]==[0,0] for r in good))
    rec=dict(rows=rows,groups=partitions)
    tmp=root/"paired.part";tmp.write_text(json.dumps(rec,indent=2)+"\n");tmp.replace(root/"paired.json")
    return rec
if __name__=="__main__":
    import sys
    print(audit(Path(sys.argv[1]))["groups"])

