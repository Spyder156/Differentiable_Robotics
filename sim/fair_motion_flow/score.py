"""Verify published ordered controls, donor tapes and initial physical conditions."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def score(folder):
    segments=defaultdict(dict);hashes={};prefix={}
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as z:
            case=json.loads(str(z["case"]))
            mode,rule=str(z["mode"]),str(z["rule"])
            n=int(z["steps"]);cuts=z["start"];ages=np.diff(cuts)
            assert cuts[0]==0 and np.all((ages>=3)&(ages<=20))
            idx=np.searchsorted(cuts,np.arange(n),side="right")-1
            assert np.array_equal(z["a"],z["plans"][idx,np.arange(n)-cuts[idx]])
            assert len(z["q"])==n+1==len(z["signatures"])
            if rule=="at10" or mode=="fixed":assert (ages==10).all()
            if rule=="donor":
                donor=folder/f"{case['donor']}_{mode}_live.npz"
                with np.load(donor) as other:tape=np.diff(other["start"])
                assert str(z["donor_sha"])==digest(donor) and np.array_equal(tape,z["donor_intervals"])
                assert np.array_equal(ages,np.resize(tape,len(ages)))
            ck=folder.parents[1]/"runs"/(mode+"_"+folder.name.split("seed")[-1])/(folder.name.split("_")[0]+".json")
            trained=json.loads(ck.read_text())
            assert str(z["model_sha"])==trained["sha256"]
            if rule=="live" and mode!="fixed":
                threshold=trained["calibration"]["threshold"]
                last=0;cut_set=set(map(int,cuts));scores=z["scores"]
                for t in range(1,n):
                    age=t-last
                    if 3<=age<20:assert np.isfinite(scores[t])
                    should=age==20 or (age>=3 and scores[t]>threshold)
                    assert should==(t in cut_set),(p,t,age)
                    if should:last=t
            row=dict(goal=int(z["success"]),steps=n,calls=len(cuts),reset=z["initial"].tolist(),
                     exposure=case["exposure"],task=case["suite"]+"_"+str(case["task"]),
                     disturbance=case["disturbance"],intervals={str(i):int(sum(ages==i)) for i in set(ages)})
            key=mode+"_"+rule;segments[case["id"]][key]=row
            prefix[case["id"],key]=(cuts.copy(),z["a"],z["signatures"])
            hashes[p.name]=digest(p)
    tables={}
    for cohort in ("nominal","familiar","withheld_long","displacement"):
        grouped=defaultdict(list)
        for case,arms in segments.items():
            for k,r in arms.items():
                if ((r["disturbance"]=="nominal" and cohort in ("nominal",r["exposure"])) or
                    (r["disturbance"]!="nominal" and cohort=="displacement")):
                    grouped[k].append(r)
        tables[cohort]={k:{field:sum(x[field] for x in rows) for field in ("goal","steps","calls")}|{"n":len(rows)}
                        for k,rows in grouped.items()}
    matched={}
    for alt in ("turn_donor","turn_at10","direct_live","fixed_live"):
        keep=[(case,a["turn_live"],a[alt]) for case,a in segments.items() if "turn_live" in a and alt in a and a[alt]["disturbance"]=="nominal"]
        for case,l,r in keep:assert l["reset"]==r["reset"]
        delta=np.asarray([l["goal"]-r["goal"] for _,l,r in keep])
        clusters=defaultdict(list)
        for _,l,r in keep:clusters[l["task"]].append(l["goal"]-r["goal"])
        groups=list(clusters.values())
        if groups:
            rng=np.random.default_rng(163)
            totals=np.array([sum(g) for g in groups]);counts=np.array([len(g) for g in groups])
            res=rng.integers(len(groups),size=(5000,len(groups)))
            ci=np.quantile(totals[res].sum(1)/counts[res].sum(1)*100,[.025,.975]).tolist()
        else:ci=None
        matched[alt]=dict(n=len(keep),gained=int((delta>0).sum()),lost=int((delta<0).sum()),task_bootstrap_pp=ci)
    prefixes={}
    for mode,alt in (("turn","donor"),("turn","at10"),("direct","donor")):
        key=mode+"_"+alt
        counts=dict(n=0,commands=0,sensors=0,median_common_ticks=None)
        common=[]
        for case,arms in segments.items():
            live=mode+"_live"
            if live not in arms or key not in arms:
                continue
            s1,a1,obs1=prefix[case,live];s2,a2,obs2=prefix[case,key]
            n=min(len(a1),len(a2))
            first=min([n]+[int(t) for t in set(s1)^set(s2) if t<n])
            common.append(first)
            counts["n"]+=1
            counts["commands"]+=int(np.array_equal(a1[:first],a2[:first]))
            counts["sensors"]+=int(np.array_equal(obs1[:first+1],obs2[:first+1]))
        if common:
            counts["median_common_ticks"]=float(np.median(common))
        prefixes[key]=counts
    return dict(completed=len(hashes),panels=tables,paired_nominal=matched,cases=segments,prefixes=prefixes,sha256=hashes)


def main(root):
    for folder in sorted((root/"native").glob("step*_seed*")):
        if not folder.is_dir():continue
        result=score(folder);p=folder/"verified.json";tmp=p.with_suffix(".part")
        tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(p)
        print(folder.name,result["completed"],result["paired_nominal"],flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)

