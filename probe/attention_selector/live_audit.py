"""Recompute the true multi-decision resource budget and paired whole-task effects."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from data import read
from protocol import BASE,OUT,save,sha
from score import Paired


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:v.copy() for k,v in z.items() if k not in ("frames","frame_ticks")}


def number(z,arm):
    n=int(z["steps"]);target=arm.split("_",1)[-1]
    kind="refresh" if arm.endswith("refresh") else "extra_pass"
    inspections=z["inspect_ticks"].astype(int);events=z["event_ticks"].astype(int);pi=z["pi_ticks"].astype(int)
    assert np.array_equal(inspections,np.arange(4,n,10))
    assert np.isin(events,inspections).all() and len(np.unique(events))==len(events)
    if arm.startswith("schedule"):assert np.array_equal(events,np.arange(14,n,40))
    segments=np.bincount(events//40,minlength=(n+39)//40)
    assert (segments[:n//40]==1).all() and (segments<=1).all()
    expected=np.arange(0,n,10)
    if kind=="refresh":expected=np.sort(np.r_[expected,events])
    assert np.array_equal(pi,expected)
    paid=int(z["passes"].sum())
    assert paid==len(pi)+(len(events) if kind=="extra_pass" else 0)
    idx=np.searchsorted(z["plan_ticks"],np.arange(n),side="right")-1
    assert np.array_equal(z["a"],z["plans"][idx,z["slot"]])
    data=dict(n=n,pi=len(pi),motor=paid,inspections=len(inspections),all_passes=paid+len(inspections),
        paid_interventions=len(events),full_blocks=n//40,terminal_partial_blocks=int(n%40>0),goal=int(z["goal"]))
    return data


def compare_prefix(a,b):
    n=min(int(a["steps"]),int(b["steps"]))
    difference=sorted(set(a["event_ticks"].tolist())^set(b["event_ticks"].tolist()))
    end=min(n,difference[0]) if difference else n
    keys={}
    for key in ("a","q","front_hash","wrist_hash","origin","slot"):
        stop=end+(key in ("q","front_hash","wrist_hash"))
        keys[key]=np.array_equal(a[key][:stop],b[key][:stop])
    for manifest,data in (("pi_ticks","proposals"),("pi_ticks","seeds"),("plan_ticks","plans")):
        am=a[manifest]<end;bm=b[manifest]<end
        keys[data]=np.array_equal(a[manifest][am],b[manifest][bm]) and np.array_equal(a[data][am],b[data][bm])
    keys["initial"]=str(a["initial"])==str(b["initial"])
    return dict(until=end,first_decision_difference=difference[0] if difference else None,
        matching=all(keys.values()),fields=keys)


def audit(group,arms):
    registry=read(BASE/"native/protocol.json");cases=registry["live"];rows=[];paired={}
    root=BASE/"native/raw"/group
    for c in cases:
        files={arm:root/(c["id"]+"__"+arm+".npz") for arm in arms}
        if not all(p.is_file() for p in files.values()):raise RuntimeError("Whole registered cohort required")
        raw={k:load(p) for k,p in files.items()}
        stats={arm:number(z,arm) for arm,z in raw.items()}
        rows.append(dict(id=c["id"],suite=c["suite"],task=c["task"],layout=c["layout"],arms=stats,
                         sha256={k:sha(p) for k,p in files.items()}))
        for left,right in combinations(arms,2):
            if left.endswith("refresh")!=right.endswith("refresh"):continue
            paired.setdefault(left+";"+right,[]).append(compare_prefix(raw[left],raw[right]))
    grp=np.array([c["suite"]+str(c["task"]) for c in cases]);cluster=Paired(grp)
    totals={arm:{k:sum(r["arms"][arm][k] for r in rows) for k in rows[0]["arms"][arm]} for arm in arms}
    contrasts={}
    for key,pairs in paired.items():
        left,right=key.split(";");a=np.array([r["arms"][left]["goal"] for r in rows]);b=np.array([r["arms"][right]["goal"] for r in rows])
        contrasts[key]=dict(paired=cluster.differences(a,b),strict_prefork=sum(r["matching"] for r in pairs),
            differed_before_first_selected_change={k:sum(not r["fields"][k] for r in pairs) for k in pairs[0]["fields"]},
            same_decisions_through_end=sum(r["first_decision_difference"] is None for r in pairs))
    record=dict(group=group,roster=len(cases),starts_per_task=2,totals=totals,comparisons=contrasts,rows=rows,prefix_audits=paired)
    save(OUT/(group+"_physical.json"),record)
    return record

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--group",default="live");p.add_argument("--arms",nargs="+");a=p.parse_args()
    audit(a.group,a.arms or read(BASE/"native/protocol.json")["live_conditions"])
