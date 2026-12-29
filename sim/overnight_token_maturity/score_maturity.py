"""Read each physical trajectory and identify which history period caused the outcome change."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(p,x):
    t=p.with_suffix(".part");t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)


def expected(mode,t):
    return np.full(len(t),True) if mode=="prefix" else t>=20 if mode=="mature_prefix" else t<20 if mode=="startup_prefix" else t==0 if mode=="reset_prefix" else np.zeros(len(t),bool)


def summary(rows,left,right,metric="goal"):
    groups=defaultdict(list)
    for r in rows:groups[r["suite"],r["task"]].append(r[left][metric]-r[right][metric])
    sizes=np.array([len(v) for v in groups.values()]);sums=np.array([sum(v) for v in groups.values()])
    ix=np.random.default_rng(516).integers(0,len(sizes),(10000,len(sizes)))
    return dict(n=len(rows),a=sum(r[left][metric] for r in rows),b=sum(r[right][metric] for r in rows),
        wins=sum(r[left][metric]>r[right][metric] for r in rows),losses=sum(r[left][metric]<r[right][metric] for r in rows),
        task_interval=np.quantile(sums[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())


def run(root):
    assert (root/"native.complete").is_file()
    spec=json.loads((root/"protocol.json").read_text());ph=sha(root/"protocol.json")
    pairs=[("full","prefix"),("full","mature_prefix"),("startup_prefix","prefix"),("full","startup_prefix"),("full","reset_prefix"),("mature_prefix","prefix")]
    rows=[];audits=[];hashes={}
    for case in spec["cases"]:
        for s in spec["seeds"]:
            stats={};waves={}
            for mode in spec["modes"]:
                path=root/"native"/f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_{mode}_{s}.npz"
                hashes[path.name]=sha(path)
                with np.load(path) as f:
                    assert f["lock"].item()==ph and f["checkpoint"].item()==spec["weights"][str(s)]
                    n=int(f["steps"]);t=f["launch"];flags=f["used_prefix"]
                    assert np.array_equal(t,np.arange(0,n,10)) and np.array_equal(flags,expected(mode,t))
                    assert np.array_equal(f["observation_ticks"],np.maximum(0,t[:,None]+np.arange(-11,1)))
                    assert np.array_equal(f["a"],np.concatenate([p[:10] for p in f["proposal"]])[:n])
                    assert np.array_equal(f["normal_current"],f["memory"][:,-1])
                    assert np.array_equal(f["proposal"][~flags],f["source_full_plan"][~flags])
                    terms=f["terminals"];held=bool((f["grasp"][:,terms]&(f["rise"][:,terms]>=.025)).any())
                    stats[mode]=dict(goal=int(f["success"]),held=int(held),eligible=int(len(terms)>0),n=n,launches=len(t))
                    waves[mode]={k:f[k] for k in ("a","q","img","z","launch","used_prefix","start","source_full_plan","normal_current","finger","grasp","rise","clauses")}
            row=dict(**case,seed=s,**stats);rows.append(row)
            for l,r in pairs:
                a,b=waves[l],waves[r];n=min(len(a["a"]),len(b["a"]))
                d=np.flatnonzero(np.any(a["a"][:n]!=b["a"][:n],axis=1));stop=int(d[0]) if len(d) else n
                common=min(n,stop+1);q=a["launch"][a["launch"]<common].size
                measurable=all(np.array_equal(a[k][:common],b[k][:common]) for k in ("q","img","z","finger","grasp","rise","clauses"))
                assert np.array_equal(a["normal_current"][:q],b["normal_current"][:q]) and np.array_equal(a["source_full_plan"][:q],b["source_full_plan"][:q])
                nt=min(len(a["launch"]),len(b["launch"]));m=np.flatnonzero(a["used_prefix"][:nt]!=b["used_prefix"][:nt])
                intervention=int(a["launch"][m[0]]) if len(m) else None
                assert stop==n or (intervention is not None and stop>=intervention)
                if intervention is None:assert stop==n and stats[l]["goal"]==stats[r]["goal"] and len(a["a"])==len(b["a"])
                audits.append(dict(**case,seed=s,contrast=l+"/"+r,initial=bool(np.array_equal(a["start"],b["start"])),common_observations=bool(measurable),
                    first_intervention=intervention,first_changed_command=stop if stop<n else None,common_current_at_queries=q))
    assert len(rows)==96 and len(hashes)==480
    assert all(x["initial"] and x["common_observations"] for x in audits)
    groups={}
    for cohort in ("original","replication","all"):
        for scope in ("all","familiar","unseen"):
            keep=[r for r in rows if (cohort=="all" or r["cohort"]==cohort) and (scope=="all" or r["exposure"]==scope)]
            vals={}
            for a,b in pairs:
                eligible=[r for r in keep if r[a]["eligible"]]
                vals[a+"/"+b]=dict(goal=summary(keep,a,b),held=summary(eligible,a,b) if eligible else None)
            groups[cohort+"/"+scope]=dict(contrasts=vals,rates={mode:sum(r[mode]["goal"] for r in keep) for mode in spec["modes"]},n=len(keep))
    save(root/"episode_digests.json",hashes);save(root/"pairs.json",audits);save(root/"outcomes.json",rows)
    result=dict(physical_rollouts=480,starts=32,seeds=3,matched_phase_comparisons=len(audits),groups=groups,
        protocol=ph,definitions={"full":"Always revise","prefix":"Always freeze past tokens","mature_prefix":"Freeze only from tick 20",
                                 "startup_prefix":"Freeze only at ticks 0 and 10","reset_prefix":"Freeze only at tick 0"})
    save(root/"scores.json",result)


if __name__=="__main__":run(Path(sys.argv[1]))
