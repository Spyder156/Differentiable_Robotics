"""Audit native command application and compare each long instruction with and without exposure."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from long_design import FOLDS,SEEDS,sha


def rates(rows):
    return dict(n=len(rows),solves=sum(r["solved"] for r in rows),lifts=sum(r["lift"] for r in rows),
        eligible=sum(r["target"] for r in rows),calls=sum(r["calls"] for r in rows),controls=sum(r["steps"] for r in rows),
        final_clause_fraction=float(np.mean([r["clause"] for r in rows])) if rows else None)


def key(r):
    return r["suite"],r["task"],r["init"],r["seed"]


def paired(a,b):
    left={key(r):r for r in a};right={key(r):r for r in b}
    gains=[];group=defaultdict(list)
    for k in sorted(left.keys()&right.keys()):
        x,y=left[k],right[k];assert x["fingerprint"]==y["fingerprint"]
        diff=x["solved"]-y["solved"];gains.append(diff);group[k[:2]].append(diff)
    if not gains:return {}
    deltas=np.array([np.mean(q) for q in group.values()])
    q=np.random.default_rng(722).choice(deltas,(5000,len(deltas))).mean(1)
    return dict(n=len(gains),tasks=len(group),wins=gains.count(1),losses=gains.count(-1),ties=gains.count(0),
        task_delta=float(deltas.mean()),task_interval=np.quantile(q,[.025,.975]).tolist())


def run(root,partial=False):
    spec=json.loads((root/"protocol.json").read_text())
    rows=[];seen={};weights={};schedules={}
    for fold in ("reference",*FOLDS):
        b=root/fold;plan=json.loads((b/"strong_protocol.json").read_text());assert plan["protocol"]==sha(root/"protocol.json")
        exposed=set(plan["exposed_task_ids"]);expected_cases={(c["suite"],c["task"],c["init"]) for c in spec["cases"]}
        for seed in SEEDS:
            for policy in plan["rules"]:
                tag=f"{policy}_{seed}";weight=b/"strong_models"/(tag+".pt");lock=weight.with_suffix(".json")
                if not lock.exists():
                    if partial:continue
                    raise FileNotFoundError(lock)
                record=json.loads(lock.read_text());weight_sha=sha(weight);lock_sha=sha(lock)
                assert weight_sha==record["weight"] and record["protocol"]==sha(b/"strong_protocol.json")
                assert record["initial_parity"]["native_command_max_abs"]==0.
                warm=b/"strong_source"/f"bidi_{seed}.json";signature=json.loads(warm.read_text())
                assert record["initial_weight"]==signature["weights"]
                weights[f"{fold}/{tag}"]=weight_sha;schedules[f"{fold}/{seed}"]=signature.get("sample_schedule")
                for rule in ([policy,"duration_draw"] if policy=="turn" else [policy]):
                    folder=b/"strong_native"/(tag+"_"+rule)
                    found=set()
                    for f in sorted(folder.glob("*.npz")):
                        with np.load(f,allow_pickle=False) as a:
                            get=lambda k:a[k].item()
                            assert get("lock")==lock_sha and get("checkpoint")==weight_sha
                            idx=int(get("task_index"));suite=get("suite");native_task=int(get("task"));ini=int(get("init"))
                            identity=(suite,native_task,ini);assert identity in expected_cases
                            assert identity not in found;found.add(identity)
                            q=a["q"];commands=a["a"];cuts=a["launch"];j=np.searchsorted(cuts,np.arange(len(q)),side="right")-1
                            assert len(q)==get("steps") and np.array_equal(commands,a["proposal"][j,np.arange(len(q))-cuts[j]])
                            fp=a["start"].tolist();assert seen.setdefault(identity,fp)==fp
                            select=a["terminals"];lift=bool((a["grasp"][:,select]&(a["rise"][:,select]>=.025)).any())
                            exposure=("familiar" if suite!="10" else ("original" if fold=="reference" else ("exposed" if idx in exposed else "withheld")))
                            rows.append(dict(suite=suite,task=native_task,init=ini,task_index=idx,instruction=get("task_name"),seed=seed,
                                fold=fold,exposure=exposure,policy=rule,solved=int(get("success")),lift=int(lift),target=int(len(select)>0),
                                steps=len(q),calls=len(cuts),clause=float(np.mean(a["clauses"][-1])),fingerprint=fp))
                    if not partial:assert found==expected_cases,(fold,tag,rule,len(found))
    groups={};contrasts={};by_task={};seed_results={}
    for category in ("exposed","withheld","familiar"):
        groups[category]={};contrasts[category]={};by_task[category]={};seed_results[category]={}
        subset=[r for r in rows if r["exposure"]==category and r["fold"]!="reference"]
        for rule in ("stock","fixed","direct","turn","duration_draw"):
            r=[x for x in subset if x["policy"]==rule];groups[category][rule]=rates(r)
            by_task[category][rule]={name:rates([x for x in r if x["instruction"]==name]) for name in sorted({x["instruction"] for x in r})}
            seed_results[category][rule]={s:rates([x for x in r if x["seed"]==s]) for s in SEEDS}
        reference=[r for r in rows if r["fold"]=="reference" and (r["suite"]!="10")== (category=="familiar")]
        groups[category]["original_parent"]=rates(reference)
        for first,second in (("turn","direct"),("turn","fixed"),("turn","duration_draw"),("turn","stock"),("stock","original_parent")):
            x=[r for r in subset if r["policy"]==first];y=reference if second=="original_parent" else [r for r in subset if r["policy"]==second]
            if category=="familiar":
                contrasts[category][first+"/"+second]={f:paired([r for r in x if r["fold"]==f],y if second=="original_parent" else [r for r in y if r["fold"]==f])for f in FOLDS}
            else:contrasts[category][first+"/"+second]=paired(x,y)
    for rule in ("stock","fixed","direct","turn","duration_draw"):
        contrasts["exposure_"+rule]=paired([r for r in rows if r["policy"]==rule and r["exposure"]=="exposed"],
                                           [r for r in rows if r["policy"]==rule and r["exposure"]=="withheld"])
    nfold={f:sum(r["fold"]==f for r in rows) for f in ("reference",*FOLDS)}
    d=dict(complete=len(rows)==759,physical_rollouts=len(rows),folds=nfold,unique_scene_starts=len(seen),groups=groups,
           contrasts=contrasts,per_instruction=by_task,per_seed=seed_results,weights=weights,warm_schedules=schedules)
    if not partial:
        assert nfold=={"reference":69,"even":345,"odd":345} and len(seen)==23
        assert all(groups[category]["turn"]["n"]==60 for category in ("exposed","withheld"))
    name="partial" if partial else "long"
    dest=root/(name+"_scores.json");tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(dest)
    if not partial:
        (root/"long_rows.json").write_text(json.dumps(rows,separators=(",",":")))
        (root/"scored.complete").write_text("759 physical rollouts verified\n")
    return d


if __name__=="__main__":
    res=run(Path(sys.argv[1]),"--partial" in sys.argv)
    print(res["folds"],{k:v["turn"]["solves"] for k,v in res["groups"].items()})

