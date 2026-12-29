"""Verify complete held-out clock rollouts, executed sequences, sensor resets and timing."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from transfer_design import SEEDS,RULES,atomic,sha


def rates(rows):
    return dict(n=len(rows),solves=sum(r["success"] for r in rows),lifts=sum(r["lift"] for r in rows),
        eligible=sum(r["target"] for r in rows),calls=sum(r["calls"] for r in rows),controls=sum(r["steps"] for r in rows))


def paired(left,right):
    bytask=defaultdict(list);gains=losses=0
    for k in sorted(left):
        a,b=left[k],right[k];d=a["success"]-b["success"];bytask[k[:2]].append(d);gains+=d>0;losses+=d<0
    s=np.array([sum(v) for v in bytask.values()]);n=len(s);count=len(next(iter(bytask.values())))
    assert all(len(v)==count for v in bytask.values())
    pmf=np.bincount(s-s.min())/n;p=np.ones(1)
    for _ in range(n):p=np.convolve(p,pmf)
    ci=(np.searchsorted(p.cumsum(),[.025,.975])+s.min()*n)/(n*count)
    return dict(n=len(left),gains=int(gains),losses=int(losses),task_delta=float(s.mean()/count),task_interval=ci.tolist())


def run(root):
    plan=json.loads((root/"protocol.json").read_text());rows={r:{} for r in RULES};audits=[]
    for seed in SEEDS:
        for c in plan["cases"]:
            fold=c["fold"];key=c["suite"],c["task"],c["init"],seed
            assert plan["tasks"][str(c["task_index"])]["fold"]==1-fold
            obs={}
            for rule in RULES:
                tag=f"{rule}_{fold}_{seed}";f=root/"native"/tag/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz"
                with np.load(f) as a:
                    assert a["checkpoint"].item()==plan["motor_weights"][str(seed)] and a["task_index"].item()==c["task_index"]
                    if rule!="fixed":
                        k=rule.split("_")[0];lock=root/"models"/f"{k}_{fold}_{seed}.json";meta=json.loads(lock.read_text())
                        assert c["task_index"] not in meta["source_ids"] and sha(lock)==a["lock"].item()
                        assert meta["weight"]==sha(lock.with_suffix(".pt"))
                    else:assert a["lock"].item()==sha(root/"protocol.json")
                    cuts=a["launch"];q=a["q"];cmd=a["a"];n=len(q);ix=np.searchsorted(cuts,np.arange(n),side="right")-1
                    assert np.array_equal(cmd,a["proposal"][ix,np.arange(n)-cuts[ix]])
                    assert all(((cuts>=t)&(cuts<t+20)).sum()==2 for t in range(0,n-19,20))
                    assert np.all(np.isin(cuts%20,[0,6,10,14])) and np.array_equal(cuts[cuts%20==0],np.arange(0,n,20))
                    if rule=="fixed":assert np.array_equal(cuts,np.arange(0,n,10))
                    else:assert np.array_equal(a["selected"],a["uniform_draw"]<a["boundary_hazard"])
                    term=a["terminals"];lift=bool((a["grasp"][:,term]&(a["rise"][:,term]>=.025)).any())
                    rec=dict(suite=c["suite"],task=c["task"],init=c["init"],fold=fold,seed=seed,task_id=c["task_index"],instruction=a["task_name"].item(),
                        success=int(a["success"]),lift=int(lift),target=int(len(term)>0),steps=n,calls=len(cuts),start=a["start"].tolist(),
                        phases={str(i):int((cuts%20==i).sum()) for i in (6,10,14)})
                    rows[rule][key]=rec;obs[rule]=(a["start"],q,cmd,a["img"],cuts)
            for sa,sb in (("turn","direct"),("turn","fixed"),("turn","turn_draw"),("direct","direct_draw")):
                x,y=obs[sa],obs[sb];n=min(len(x[2]),len(y[2]));d=np.flatnonzero(np.any(x[2][:n]!=y[2][:n],axis=1));j=int(d[0]) if len(d) else n
                epochs=sorted(i for i in set(x[4])^set(y[4]) if i<n)
                audits.append(dict(key=key,contrast=sa+"/"+sb,identical_reset=bool(np.array_equal(x[0],y[0])),
                    common_inputs=bool(np.array_equal(x[1][:min(j+1,n)],y[1][:min(j+1,n)]) and np.array_equal(x[3][:min(j+1,n)],y[3][:min(j+1,n)])),
                    first_command_difference=j if j<n else None,first_schedule_difference=int(epochs[0]) if epochs else None))
    assert all(len(r)==180 for r in rows.values());bad=[a for a in audits if not(a["identical_reset"] and a["common_inputs"])]
    out=dict(complete=True,physical_rollouts=900,distinct_starts=60,held_clock_instructions=30,same_motor_pairs=len(audits),sensor_mismatches=bad,
        rates={s:rates(list(v.values())) for s,v in rows.items()},per_seed={s:{k:rates([r for r in a.values() if r["seed"]==s]) for k,a in rows.items()} for s in SEEDS},
        suites={suite:{k:rates([r for r in a.values() if r["suite"]==suite]) for k,a in rows.items()} for suite in ("spatial","object","goal")},
        contrasts={p+"/"+q:paired(rows[p],rows[q]) for p,q in (("turn","direct"),("turn","fixed"),("turn","turn_draw"),("direct","direct_draw"),("direct","fixed"))})
    atomic(root/"transfer_rows.json",{k:list(v.values()) for k,v in rows.items()});atomic(root/"prefixes.json",audits)
    atomic(root/"transfer_scores.json",out);(root/"scored.complete").write_text("900 native motor-familiar task trials.\n")


if __name__=="__main__":run(Path(sys.argv[1]))
