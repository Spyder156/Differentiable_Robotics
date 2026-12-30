"""Audit clean prefixes, force application, terminal outcomes, and recovery on the named object."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def effect(rows):
    by_task=defaultdict(list)
    for r in rows:by_task[r["task"]].append(r["goals"][0]-r["goals"][1])
    values=np.array([np.mean(v)*100 for v in by_task.values()])
    ids=np.random.default_rng(9871).integers(len(values),size=(10000,len(values)))
    return [round(float(q),2) for q in np.quantile(values[ids].mean(1),[.025,.975])]


def check_pair(root,case,mode):
    source=Path("/workspace/fair_teacher/target")
    with np.load(source/(case+"_"+mode+".npz")) as ref, np.load(root/"target"/(case+"_"+mode+"_sham.npz")) as clean:
        anchor=json.loads(str(clean["physics"]))["trigger"]
        rows={}
        for arm in (("live",) if mode=="fixed" else ("live","borrowed")):
            with np.load(root/"target"/(case+"_"+mode+"_"+arm+".npz")) as z:
                physics=json.loads(str(z["physics"]));t=physics["trigger"];i=physics["index"]
                n=int(z["steps"]);cut=z["starts"];a=z["a"];q=z["q"];sig=z["signatures"]
                assert len(q)==n+1 and len(a)==n and bool(z["success"])==bool(z["clauses"][-1].all())
                owner=np.searchsorted(cut,np.arange(n),side="right")-1
                assert np.array_equal(a,z["plans"][owner,np.arange(n)-cut[owner]])
                assert physics["force_restored"] and physics["friction_restored"]
                if t is not None:
                    assert physics["applied"]==list(range(t,min(t+4,n)))
                    assert physics["friction"]==list(range(t,min(t+6,n)))
                    assert bool(z["grasp"][t,i]) and z["rise"][t,i]>=.025
                if arm=="borrowed":
                    limit=min(n,int(ref["steps"]))
                    assert np.array_equal(cut[cut<limit],ref["starts"][ref["starts"]<limit])
                if mode=="fixed":
                    assert np.array_equal(cut,np.arange(0,n,8))
                else:
                    ages=np.arange(n)-cut[np.maximum(0,np.searchsorted(cut,np.arange(n),side="left")-1)]
                    eligible=(ages>=3)&(ages<10)
                    scores=z["scores"];threshold=json.loads(Path("/workspace/fair_teacher/thresholds.json").read_text())[mode]["threshold"]
                    predicted=np.flatnonzero((np.arange(n)==0)|(ages==10)|(eligible&(scores>threshold)))
                    lower=int(ref["steps"]) if arm=="borrowed" else 0
                    assert np.array_equal(cut[cut>=lower],predicted[predicted>=lower])
                k=min(n,int(ref["steps"]),t+1 if t is not None else n)
                # The action which first experiences force still came from the same pre-force observation.
                strict=(t==anchor and np.array_equal(z["initial"],ref["initial"]) and
                        np.array_equal(a[:k],ref["a"][:k]) and np.array_equal(sig[:k],ref["signatures"][:k]))
                lost=False;fell=False;regained=False
                if t is not None:
                    end=min(n+1,t+13);g=z["grasp"][:,i].astype(bool);height=z["rise"][:,i]
                    lost=bool((~g[t+1:end]).any())
                    # Both criteria must occur in the same observed frame after the intervention.
                    fall=np.flatnonzero((~g[t+1:end])&(height[t]-height[t+1:end]>=.010))
                    fell=bool(len(fall))
                    if fell:
                        after=t+2+int(fall[0])
                        regained=bool((g[after:]&(height[after:]>=.025)).any())
                rows[arm]=dict(goal=int(z["success"]),n=n,calls=len(cut),trigger=t,clean_prefix=bool(strict),
                               sha=str(z["original_sha"]),released=lost,dropped_10mm=fell,reacquired_after_drop=regained)
        paired=dict(case=case,task=case.split("_i")[0],mode=mode,sham_goal=int(clean["success"]),
                    sham_trajectory_exact=bool(clean["observations_exact"] and clean["state_exact"] and clean["goal_exact"] and clean["initial_exact"]),
                    arms=rows)
        if "borrowed" in rows:
            paired["goals"]=[rows["live"]["goal"],rows["borrowed"]["goal"]]
            with np.load(root/"target"/(case+"_"+mode+"_live.npz")) as a,np.load(root/"target"/(case+"_"+mode+"_borrowed.npz")) as b:
                t=anchor if anchor is not None else min(len(a["a"]),len(b["a"]))-1
                paired["exact_disturbed_pair"]=bool(np.array_equal(a["initial"],b["initial"]) and
                    np.array_equal(a["signatures"][:t+1],b["signatures"][:t+1]) and np.array_equal(a["a"][:t+1],b["a"][:t+1]))
        return paired


def main(root):
    reg=json.loads((root/"registration.json").read_text())
    rows=[check_pair(root,c,m) for c in reg["cases"] for m in ("turn","direct","fixed")]
    groups={}
    for m in ("turn","direct","fixed"):
        rs=[r for r in rows if r["mode"]==m]
        stats={"sham_goals":sum(r["sham_goal"] for r in rs),"clean_replay_exact":sum(r["sham_trajectory_exact"] for r in rs),"n":len(rs)}
        for arm in rs[0]["arms"]:
            data=[r["arms"][arm] for r in rs]
            stats[arm]={k:sum(r[k] for r in data) for k in ("goal","n","calls","clean_prefix","released","dropped_10mm","reacquired_after_drop")}
            stats[arm]["triggered"]=sum(r["trigger"] is not None for r in data)
        if m!="fixed":
            stats.update(only_live=sum(r["goals"]==[1,0] for r in rs),only_borrowed=sum(r["goals"]==[0,1] for r in rs),
                         exact_disturbed_pair=sum(r["exact_disturbed_pair"] for r in rs),interval_pp=effect(rs))
        groups[m]=stats
    (root/"verified.json").write_text(json.dumps(dict(groups=groups,rows=rows),indent=2)+"\n")


if __name__=="__main__":main(Path(sys.argv[1]))

