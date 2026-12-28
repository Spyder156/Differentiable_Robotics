"""Audit the prospective, fully deployed gripper-only comparison on every sealed native scene."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def first(x):
    a=np.flatnonzero(x);return int(a[0]) if len(a) else None


def sustained(x,k):
    b=np.flatnonzero(np.diff(np.r_[False,x,False]))
    return any(t-s>=k for s,t in zip(b[::2],b[1::2]))


def analyze(root):
    proto=read(root/"protocol.json");rows=[];comparisons=[];stats={}
    expected={m for m in proto["variants"]}
    for case in proto["cohort"]:
        allrows={}
        for m in expected:
            key=f'{case["suite"]}_{case["task"]}_{case["init"]}_{m}'
            p=root/"native"/(key+".npz");receipt=read(root/"receipts"/(key+".json"))
            assert sha(p)==receipt["sha256"] and p.stat().st_size==receipt["size"]
            with np.load(p,allow_pickle=False) as f:
                a={k:f[k] for k in f.files if k not in ("rgb",)}
            assert str(a["lock"])==sha(root/"native_lock.json")
            assert bool(a["goal"])==bool(a["clauses"][-1].all()) and len(a["clauses"])==int(a["steps"])+1
            assert np.array_equal(a["calls"],np.arange(0,int(a["steps"]),10))
            assert np.array_equal(a["applied"][:,:6],a["nominal"][:,:6])
            if m=="parent":assert np.array_equal(a["applied"],a["nominal"])
            targets=a["terminals"];non=np.flatnonzero(~np.isin(np.arange(len(a["objects"])),np.r_[targets,a["receivers"]]))
            g=a["grasp"][:,targets];u=(a["rise"][:,targets]>=.025)&g
            c=a["finger"][:,targets,:].any((1,2));goals=json.loads(str(a["goals"]));of=~a["clauses"][0]&a["clauses"].any(0);placed=any(v and name[0] in ("on","in") for v,name in zip(of,goals))
            command=a["applied"][:,6];nominal=a["nominal"][:,6]
            v=dict(key=key,suite=case["suite"],task=case["task"],init=case["init"],group=case["group"],mode=m,steps=int(a["steps"]),goal=bool(a["goal"]),
                place=bool(placed),contact=bool(c.any()),grasp=bool(g.any()),lift=bool(u.any()),sustained_grasp=any(sustained(seq,3) for seq in g.T),
                wrong_grasp=bool(a["grasp"][:,non].any()),close=sustained(command>.5,5),switches=int((np.sign(command[1:])!=np.sign(command[:-1])).sum()),
                overrides=int((command!=nominal).sum()),calls=len(a["calls"]),targets=[str(a["objects"][i]) for i in targets],
                first_touch=first(c),first_grasp=first(g.any(1)),first_lift=first(u.any(1)),first_close=first(command>.5),
                near35=bool((a["pad"].max(2).min(1)<=.035).any()),min_dist_mm=float(a["pad"].max(2).min()*1000))
            rows.append(v);allrows[m]=(a,v)
        for pair in (("event","parent"),("bce","parent"),("event","bce")):
            left,L=allrows[pair[0]];right,R=allrows[pair[1]];n=min(L["steps"],R["steps"])
            assert left["initial"]==right["initial"] and left["camera"]==right["camera"]
            first_diff=first(np.any(left["applied"][:n]!=right["applied"][:n],axis=1));cut=n if first_diff is None else first_diff
            # The interventions differ only in the gripper. After its first change, both policies react live to their own inputs.
            prefix=all(np.array_equal(left[k][:cut+1],right[k][:cut+1]) for k in ("pos","clauses","grasp","pad"))
            prefix &= np.array_equal(left["q"][:min(cut+1,n)],right["q"][:min(cut+1,n)])
            only_grip=first_diff is None or np.array_equal(left["applied"][first_diff,:6],right["applied"][first_diff,:6])
            comparisons.append(dict(left=pair[0],right=pair[1],suite=L["suite"],task=L["task"],group=L["group"],init=L["init"],common_prefix=cut,physical_prefix_exact=bool(prefix),
                first_change_only_grip=bool(only_grip),first_changed=first_diff,
                **{k:int(L[k])-int(R[k]) for k in ("goal","place","grasp","lift","contact","near35","wrong_grasp","switches","calls","steps")}))
    assert len(rows)==51 and len(comparisons)==51
    fields=("goal","place","contact","grasp","sustained_grasp","lift","wrong_grasp","close","near35","switches","overrides","steps","calls")
    for g in ("familiar","withheld10","unseen90","all_heldout","all"):
        for m in expected:
            vals=[x for x in rows if x["mode"]==m and (g=="all" or x["group"]==g or (g=="all_heldout" and x["group"]!="familiar"))]
            stats[g+"/"+m]={"n":len(vals),**{k:sum(v[k] for v in vals) for k in fields}}
    deltas={}
    for l,r in (("event","parent"),("bce","parent"),("event","bce")):
        for g in ("familiar","all_heldout","all"):
            v=[x for x in comparisons if x["left"]==l and x["right"]==r and (g=="all" or x["group"]==g or (g=="all_heldout" and x["group"]!="familiar"))]
            deltas[l+"_vs_"+r+"/"+g]={k:[sum(x[k]>0 for x in v),sum(x[k]<0 for x in v)] for k in ("goal","place","contact","grasp","lift")}
    out=dict(rows=rows,pairs=comparisons,totals=stats,outcome_switches=deltas,n=51,
             strict_comparator_prefixes=sum(v["physical_prefix_exact"] and v["first_change_only_grip"] for v in comparisons),
             native_lock=sha(root/"native_lock.json"))
    (root/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);p=a.parse_args();print(json.dumps(analyze(p.root)["totals"],indent=2))
