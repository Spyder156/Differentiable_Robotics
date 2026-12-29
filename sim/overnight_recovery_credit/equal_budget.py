"""Compare fitted utility readouts at exactly equal calls in each task and physical condition."""
from collections import Counter,defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from prepare import save,sha


def read(p):
    return json.loads(p.read_text())


def inputs(root, cohort):
    old=root/"recovery_credit"; fresh=root/"recovery_replication";area=root/"path_area"
    if cohort=="original":
        rows=read(old/"rows.json")[60:]
        source=read(old/"goals.json")
        goals=[[source[x["id"]][k] for k in ("carry","decision")] for x in rows]
        pred={k:v[60:] for k,v in read(old/"predictions.json").items()}
        areas=read(area/"source_decisions.json")
        area_ids=areas["ids"][60:];skip=60
        assert (old/"verified.json").is_file()
    else:
        assert (fresh/"verified.json").is_file() and (area/"verified.json").is_file()
        rows=[json.loads(v) for v in (fresh/"cases.jsonl").read_text().splitlines()]
        for x in rows:x["task"]=x["task_name"]
        ids=[x["id"] for x in rows];scores=read(fresh/"choices.json");goals=[]
        for row in rows:
            pair=[]
            for k in ("carry","decision"):
                with np.load(fresh/"branches"/(row["id"]+"_"+k+".npz")) as f:pair.append(int(f["goal"]))
            goals.append(pair)
        pred={key:[scores[i][key+"/positive"]["score"] for i in ids] for key in ("turn/adapted","turn/frozen","direct/adapted","direct/frozen")}
        areas=read(area/"fresh_decisions.json");area_ids=areas["ids"];skip=0
    assert len(set(area_ids))==len(area_ids)
    lookup={k:i for i,k in enumerate(area_ids)}
    ids=[x["id"] for x in rows]
    assert set(ids)==set(lookup),(ids[0],area_ids[0])
    for key,result in areas["models"].items():
        v=result["prediction"][skip:]
        pred["path/"+key]=[v[lookup[i]] for i in ids]
    assert len(pred)==16
    return rows,np.asarray(goals),{k:np.asarray(v) for k,v in pred.items()}


def score(root,cohort):
    rows,goals,utilities=inputs(root,cohort)
    ids=[r["id"] for r in rows]
    condition=defaultdict(list)
    for i,r in enumerate(rows):condition[r["task"],r["mode"]].append(i)
    capacity=2 if cohort=="original" else 1
    assert len(condition)==45 and all(len(v)==2*capacity for v in condition.values())
    delta=goals[:,1]-goals[:,0]
    calls={k:np.zeros(len(ids),bool) for k in utilities}
    oracle=np.zeros(len(ids),bool)
    tie=lambda i:hashlib.sha256(ids[i].encode()).hexdigest()
    distributions={}
    for cell,indices in condition.items():
        for k,u in utilities.items():
            chosen=sorted(indices,key=lambda i:(-u[i],tie(i)))[:capacity]
            calls[k][chosen]=True
        oracle[sorted(indices,key=lambda i:(-delta[i],tie(i)))[:capacity]]=True
        hist=Counter(int(goals[indices,0].sum()+delta[list(g)].sum()) for g in combinations(indices,capacity))
        weights=np.zeros(max(hist)+1)
        for value,count in hist.items():weights[value]=count/sum(hist.values())
        distributions[cell]=weights
    report={}
    for subgroup in ("all","familiar","heldout"):
        ix=np.array([subgroup=="all" or bool(r["heldout"])==(subgroup=="heldout") for r in rows])
        task=np.asarray([r["task"] for r in rows]);ts=sorted(set(task[ix]));n=int(ix.sum())
        dist=np.array([1.])
        for (name,c),w in distributions.items():
            if name in ts:dist=np.convolve(dist,w)
        assert abs(dist.sum()-1)<1e-10
        expectation=float(dist@np.arange(len(dist)))
        outcomes={k:np.where(c,goals[:,1],goals[:,0]) for k,c in calls.items()}
        entries={}
        for k,v in outcomes.items():
            amount=int(v[ix].sum());num=int(calls[k][ix].sum());assert num==n//2
            entries[k]=dict(goals=amount,calls=num,tail_probability=float(min(1.,dist[amount:].sum())),
                            rescued=int(((v>goals[:,0])&ix).sum()),spoiled=int(((v<goals[:,0])&ix).sum()))
        boot=np.random.default_rng(941).integers(0,len(ts),(10000,len(ts)))
        contrasts={}
        pairs=[("turn/"+x,"direct/"+x) for x in ("frozen","adapted")]
        for src in ("frozen","adapted"):
            for a,b in (("area","ordered"),("area","chord"),("chord_area","ordered"),("chord_area","chord")):
                pairs.append(("path/"+src+"_"+a,"path/"+src+"_"+b))
        for a,b in pairs:
            diff=outcomes[a]-outcomes[b];means=np.array([diff[ix&(task==t)].mean() for t in ts])
            ci=np.quantile(means[boot].mean(1),[.025,.975])
            contrasts[a+" vs "+b]=dict(first=int(outcomes[a][ix].sum()),second=int(outcomes[b][ix].sum()),
                wins=int(((diff>0)&ix).sum()),losses=int(((diff<0)&ix).sum()),task_delta=float(means.mean()),task_interval=ci.tolist())
        report[subgroup]=dict(n=n,tasks=len(ts),calls=n//2,oracle=int(np.where(oracle,goals[:,1],goals[:,0])[ix].sum()),
            blind_expected=expectation,conditional_null_goal_distribution=dist.tolist(),heads=entries,paired=contrasts)
    out=root/"recovery_credit/equal_budget";out.mkdir(exist_ok=True)
    protocol=Path(__file__).with_name("equal_budget.json")
    save(out/"protocol.json",read(protocol))
    save(out/(cohort+".json"),dict(protocol=sha(protocol),conditions=45,groups=report,case_ids=ids,
                                  selected={k:v.astype(int).tolist() for k,v in calls.items()}))
    return report


if __name__=="__main__":
    result=score(Path(sys.argv[1]),sys.argv[2]);a=result["all"]
    print("Fixed budget",a["calls"],"random",a["blind_expected"],"oracle",a["oracle"])
    print({key:d["goals"] for key,d in a["heads"].items()})

