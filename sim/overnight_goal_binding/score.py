"""Read every physical trace and attribute reached destinations to instruction and boundary."""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def inspect(path):
    with np.load(path, allow_pickle=False) as f:
        get=lambda k:f[k].item()
        acts,starts,plans=f["a"],f["launch"],f["proposal"]
        i=np.searchsorted(starts,np.arange(len(acts)),side="right")-1
        assert np.array_equal(acts,plans[i,np.arange(len(acts))-starts[i]])
        for t in range(0,len(acts)-11,12):
            assert sum((starts>=t)&(starts<t+12))==2
        flags=f["flags"]
        assert flags.shape==(len(acts)+1,2) and not flags[:-1].any()
        tgt=get("request")
        assert bool(flags[-1,tgt])==get("success") and bool(flags[-1,1-tgt])==get("wrong")
        p=f["p"].reshape(-1,2);eligible=f["candidate"]%12!=10
        gap=np.abs(p[:,0]-p[:,1]);u=f["u"]
        r=dict(pair=get("pair"),origin=get("origin"),init=get("init"),request=tgt,
            success=get("success"),wrong=get("wrong"),tag=get("tag"),steps=len(acts),calls=len(starts),
            identity=tuple(f["start"].tolist()),lock=get("lock"),probes=len(p),eligible=int(eligible.sum()),
            p_gap=float(gap.sum()),signed_cos=float(f["signed_cosine"].sum()),plan_l1=float(f["other_plan_l1"].sum()),
            threshold_flip=int((((p[:,0]>u)!=(p[:,1]>u))&eligible).sum()))
        return r,[acts,f["q"],f["img"],starts]


def first_change(a,b):
    n=min(len(a),len(b));diff=np.flatnonzero(np.any(a[:n]!=b[:n],axis=tuple(range(1,a.ndim))))
    return int(diff[0]) if len(diff) else n


def run(base,partial=False):
    protocol=json.loads((base/"protocol.json").read_text())
    import hashlib
    signature=hashlib.sha256((base/"protocol.json").read_bytes()).hexdigest()
    results={};arrays={};identities={};pairs=defaultdict(dict);arms=defaultdict(list)
    for path in sorted((base/"native").glob("*/*.npz")):
        r,a=inspect(path)
        method,seed,rule=r["tag"].split("_",2)
        case=(r["pair"],r["origin"],r["init"]);id=(case,int(seed),method,rule,r["request"])
        assert r["identity"]==identities.setdefault(case,r["identity"])
        assert r["lock"]==signature and id not in results
        results[id]=r;arrays[id]=a
        pairs[(case,int(seed),method,rule)][r["request"]]=r
        arms[f"{method}/{rule}"].append(r)
    summary={}
    for arm,records in arms.items():
        v=list(arms[arm]);n=len(v);probes=sum(r["probes"] for r in v)
        correct=sum(r["success"] for r in v);wrong=sum(r["wrong"] for r in v)
        switched=[];both=0;action_start=[]
        for (case,seed,method,rule),twin in pairs.items():
            if f"{method}/{rule}"!=arm or len(twin)!=2:continue
            both+=int(twin[0]["success"] and twin[1]["success"])
            switched.append((int(twin[0]["success"])+int(twin[1]["success"])-int(twin[0]["wrong"])-int(twin[1]["wrong"]))/2)
            paths=[arrays[case,seed,method,rule,j] for j in (0,1)]
            k=first_change(paths[0][0],paths[1][0]);ncommon=min(k+1,len(paths[0][0]),len(paths[1][0]))
            assert all(np.array_equal(paths[0][j][:ncommon],paths[1][j][:ncommon]) for j in (1,2))
            action_start.append(k)
        summary[arm]=dict(n=n,requested=int(correct),other=int(wrong),timeout=int(n-correct-wrong),
            paired_world_seeds=len(switched),both_instructions_reached_their_own_goal=both,
            instruction_specificity=float(np.mean(switched)) if switched else None,
            median_first_applied_motor_change=float(np.median(action_start)) if action_start else None,
            average_abs_p_change=sum(r["p_gap"] for r in v)/probes if probes else None,
            mean_signed_turn_cosine=sum(r["signed_cos"] for r in v)/probes if probes else None,
            mean_counterfactual_plan_l1=sum(r["plan_l1"] for r in v)/probes if probes else None,
            allocation_crossings=sum(r["threshold_flip"] for r in v),eligible=sum(r["eligible"] for r in v))
    timing=[];different=0
    for (case,seed,method,rule,request),x in results.items():
        key=(case,seed,"turn","other_clock",request)
        if method!="turn" or rule!="own" or key not in results:continue
        natural=(case,seed,method,rule,request)
        a,b=arrays[natural],arrays[key]
        k=first_change(a[0],b[0]);n=min(k+1,len(a[0]),len(b[0]))
        assert all(np.array_equal(a[j][:n],b[j][:n]) for j in (1,2))
        different+=int(not np.array_equal(a[3],b[3]))
        timing.append(int(x["success"])-int(results[key]["success"]))
    d=dict(complete=len(results)==288,physical_trajectories=len(results),distinct_worlds=len(identities),
        methods=summary,clock_language_only=dict(comparisons=len(timing),changed_schedules=different,
        correct_goal_gains=timing.count(1),correct_goal_losses=timing.count(-1),ties=timing.count(0)),
        scope=protocol["scope"])
    if not partial:assert d["complete"] and len(identities)==12 and len(timing)==72
    dest=base/("partial_scores.json" if partial else "scores.json")
    tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(dest)
    return d


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),"--partial" in sys.argv),indent=2))

