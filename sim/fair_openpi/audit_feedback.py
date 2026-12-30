"""Verify every continued fit, launch and executed command in the physical feedback comparison."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(root):
    parent=root.parent/"pi_mini"
    receipts={}
    for p in (root/"runs").glob("*/step43200.json"):
        r=json.loads(p.read_text())
        old=json.loads((parent/"runs"/f"{r['mode']}_{r['seed']}"/"step38400.json").read_text())
        assert r["extra"]==4800 and r["batch"]==8 and r["parent"]==old["sha256"]
        assert r["sha256"]==hashlib.sha256(p.with_suffix(".msgpack").read_bytes()).hexdigest()
        receipts[r["arm"],r["seed"]]=r
    assert len(receipts)==24
    for seed in (11,22,33):
        assert len({r["draw"] for r in receipts.values() if r["seed"]==seed})==1
    groups=defaultdict(dict)
    for p in (root/"native").glob("step43200_seed*/*.npz"):
        seed=int(p.parent.name.split("seed")[-1])
        with np.load(p) as z:
            c=json.loads(str(z["case"]));arm=str(z["variant"]);rule=str(z["rule"]);r=receipts[arm,seed]
            assert c["init"]==27 and c["dy"]==0
            assert str(z["mode"])==r["mode"] and str(z["model_sha"])==r["sha256"]
            start=z["start"];n=int(z["steps"]);time=np.arange(n)
            assert start[0]==0 and n==len(z["a"])
            own=np.searchsorted(start,time,side="right")-1;age=time-start[own]
            assert np.array_equal(z["a"],z["plans"][own,age])
            if r["mode"] in ("turn","direct") and rule=="live":
                elapsed=np.r_[0,age[:-1]+1];legal=(elapsed>=3)&(elapsed<10)
                expected=np.flatnonzero((time==0)|(elapsed==10)|(legal&(z["scores"]>r["source"]["threshold"])))
            else:expected=np.arange(0,n,8)
            assert np.array_equal(start,expected)
            groups[c["id"],seed][arm+"_"+rule]=dict(goal=int(z["success"]),calls=len(start),steps=n,reset=z["initial"].tolist())
    assert len(groups)==120 and all(len(arms)==10 for arms in groups.values())
    assert all(len({a["reset"][0] for a in arms.values()})==1 for arms in groups.values())
    summary={}
    for arm in sorted(next(iter(groups.values()))):
        rows=[v[arm] for v in groups.values()]
        summary[arm]=dict(n=len(rows),goals=sum(r["goal"] for r in rows),calls=sum(r["calls"] for r in rows),
                          steps=sum(r["steps"] for r in rows),seeds={str(s):sum(v[arm]["goal"] for (c,seed),v in groups.items() if s==seed) for s in (11,22,33)})
    result=dict(rows=len(groups),arms=summary,exact_all_resets=sum(len({tuple(a["reset"]) for a in arms.values()})==1 for arms in groups.values()))
    (root/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

