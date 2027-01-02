"""Compare issued commands with the command still available in the previous ACT plan."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def record(root,arm,step,cid):
    path=root/"runs/held"/arm/str(step)/(cid+".npz")
    receipt=json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt["raw_sha256"]:
        raise ValueError("Unverified action tape")
    with np.load(path,allow_pickle=False) as z:
        return receipt,{k:z[k] for k in ("action","due","launch","age")}


def measure(d,n):
    act=d["action"][:n]
    previous=d["due"][:n]
    starts=d["launch"][d["launch"]<n]
    mask=np.ones(n,dtype=bool)
    mask[starts]=False
    np.testing.assert_array_equal(act[mask],previous[mask])
    change=starts[1:]
    if not len(change):
        raise ValueError("Common prefix does not contain a refresh")
    # The saved age on opening is the old queue's age just before the new plan was issued.
    age=np.arange(n)-starts[np.searchsorted(starts,np.arange(n),side="right")-1]
    return dict(common_controls=n,refreshes=len(change),refreshes_per_100=100*len(change)/n,
                late_command_fraction=float(np.mean(age>=10)),
                arm_refresh_change=float(np.abs(act[change,:6]-previous[change,:6]).mean()),
                jaw_refresh_reversals=int(np.sum((act[change,6]>0)!=(previous[change,6]>0))),
                jaw_reversal_fraction=float(np.mean((act[change,6]>0)!=(previous[change,6]>0))),
                arm_tick_change=float(np.abs(np.diff(act[:,:6],axis=0)).mean()))


def run(root,step):
    roster=json.loads((root/"registry/held.json").read_text())["cases"]
    arms=("native_return","geometry_return")
    rows=[]
    for c in roster:
        entries=[record(root,a,step,c["id"]) for a in arms]
        if len({r["initial_sha256"] for r,_ in entries})!=1:
            raise ValueError("Paired case has different initial states")
        n=min(len(d["action"]) for _,d in entries)
        out=dict(case=c["id"],n=n,success={a:r["success"] for a,(r,_) in zip(arms,entries)})
        for a,(_,d) in zip(arms,entries):
            out[a]=measure(d,n)
        rows.append(out)
    fields=("refreshes_per_100","late_command_fraction","arm_refresh_change","jaw_reversal_fraction","arm_tick_change")
    stats={a:{k:float(np.mean([r[a][k] for r in rows])) for k in fields} for a in arms}
    demos={a:json.loads((root/"profiles"/f"validation_{a}_{step}.json").read_text())["episode_mean"] for a in arms}
    path=root/"profiles"/f"issued_refresh_{step}.json"
    path.write_text(json.dumps(dict(step=step,raw_cases=len(rows),source_validation=demos,
                                    rollout_case_means=stats,rows=rows),indent=2)+"\n")
    print(json.dumps(dict(validation=demos,physical=stats)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("step",type=int)
    a=p.parse_args()
    run(a.root,a.step)
