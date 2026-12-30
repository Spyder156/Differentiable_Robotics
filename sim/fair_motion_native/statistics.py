"""Matched native returns, task-resampled uncertainty, and equal paid-call comparisons."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from audit import audit,digest,index,measure_lineage,write
from budget import BUDGETS,rate


def arm(tag):
    match=re.fullmatch(r"(.+)_(11|22|33)_(live|donor|at6|at10|rotated|source_mean|source_shuffle|opposite)",tag)
    assert match,tag
    return match[1],int(match[2]),match[3]


def totals(rows):
    if not rows:return dict(n=0,goals=0)
    paid=sum(r["calls"] for r in rows);time=sum(r["steps"] for r in rows)
    intervals=[d for r in rows for d in r["elapsed"]]
    return dict(n=len(rows),goals=sum(r["success"] for r in rows),steps=time,queries=paid,
                calls_per_100=100*paid/time,mean_calls=paid/len(rows),mean_native_seconds=time/20/len(rows),
                complete_intervals=len(intervals),mean_interval=float(np.mean(intervals)) if intervals else None,
                target_opportunities=sum(r["named_target"]for r in rows),acquired=sum(r["grasp"] for r in rows),
                lifted=sum(r["lift"]for r in rows),donor_extended_cases=sum(r["extrapolated_ticks"]>0 for r in rows),
                donor_extended_fraction=sum(r["extrapolated_ticks"]for r in rows)/time,
                development_shadow_ticks=sum(r["shadow_ticks"] for r in rows))


def budget_band(draw,groups,rv,budgets):
    cut=np.arange(max(r["calls"] for rr in rv for r in rr)+1)
    group_idx={g:i for i,g in enumerate(groups)};ng=len(groups)
    results=[]
    for rows in rv:
        c=np.zeros((ng,len(cut)));s=np.zeros_like(c);n=np.zeros(ng)
        for r in rows:
            j=group_idx[r["suite"],r["task"]]
            c[j]+=np.minimum(cut,r["calls"]);s[j]+=r["success"]*(r["calls"]<=cut);n[j]+=1
        denom=(draw@n)[:,None]
        costs=(draw@c)/denom;values=(draw@s)/denom
        def interpolate(target):
            valid=costs[:,-1]>=target-1e-12
            right=np.argmax(costs>=target-1e-12,axis=1);left=np.maximum(0,right-1)
            k=np.arange(len(costs));low=costs[k,left];gap=costs[k,right]-low
            frac=np.divide(target-low,gap,out=np.zeros_like(gap),where=gap>0)
            estimate=values[k,left]+frac*(values[k,right]-values[k,left])
            estimate[~valid]=np.nan
            return estimate
        results.append([interpolate(b)for b in budgets])
    return results


def compare(group,records,a,b,mask,mode,draws=5000):
    x={(arm(r["tag"])[1],r["id"]):r for r in records if arm(r["tag"])[::2]==a and mask(r)}
    y={(arm(r["tag"])[1],r["id"]):r for r in records if arm(r["tag"])[::2]==b and mask(r)}
    keys=sorted(set(x)&set(y))
    if not keys:return {}
    A=[x[k]for k in keys];B=[y[k]for k in keys]
    subjects=sorted({(r["suite"],r["task"])for r in A});subjects_ix={k:i for i,k in enumerate(subjects)}
    n=len(keys);g=len(subjects);ix=np.array([subjects_ix[r["suite"],r["task"]] for r in A],int)
    X=np.asarray([r["success"]for r in A],int);Y=np.asarray([r["success"]for r in B],int)
    rand=np.random.default_rng(514718);draw=rand.multinomial(g,[1/g]*g,size=draws)
    sizes=np.bincount(ix,minlength=g);den=draw@sizes;group_delta=np.bincount(ix,weights=X-Y,minlength=g)
    diff=100*(draw@group_delta)/den;ci=np.quantile(diff,[.025,.975]).tolist()
    res=dict(n=n,tasks=g,seeds=sorted({k[0]for k in keys}),a=totals(A),b=totals(B),gain=int((X>Y).sum()),loss=int((X<Y).sum()),
             delta_pp=100*float((X-Y).mean()),task_cluster_95_pp=ci,
             all_start_hashes_equal=sum(u["start"]==v["start"]for u,v in zip(A,B)),
             same_checkpoint=all(u["passed_initials"]==v["passed_initials"]for u,v in zip(A,B)),
             matched=[f"{seed}/{name}" for seed,name in keys])
    if not mode:return res
    band=budget_band(draw,subjects,(A,B),BUDGETS)
    budget={}
    for i,k in enumerate(BUDGETS):
        xa=rate([r["calls"]for r in A],X,k);yb=rate([r["calls"]for r in B],Y,k)
        if xa is None or yb is None:
            budget[str(k)]=dict(in_support=False);continue
        delta=100*(band[0][i]-band[1][i]);compute=np.isfinite(delta)
        budget[str(k)]=dict(in_support=True,a=xa,b=yb,delta_pp=100*(xa["success"]-yb["success"]),bootstrap_supported=int(compute.sum()),
                           task_cluster_95_pp=np.quantile(delta[compute],[.025,.975]).tolist() if compute.any() else None)
    res["equal_mean_paid_queries"]=budget
    if res["same_checkpoint"]:
        qa=[]
        for u,v in zip(A,B):
            dest=group/"paired_audit"/(u["tag"]+"__"+v["tag"])/(u["id"]+".json")
            if not dest.exists():
                cache=measure_lineage(group/u["path"],group/v["path"]);write(dest,cache)
            else:cache=json.loads(dest.read_text())
            qa.append(cache)
        strict=[i for i,q in enumerate(qa) if q["strict"]]
        res["lineage"]=dict(strict=len(strict),strict_goals=[int(X[strict].sum()),int(Y[strict].sum())],
              incomequal=sum(q["same_calls_in_common"] for q in qa),
              common_time_calls=[sum(q["calls_a_in_common"]for q in qa),sum(q["calls_b_in_common"]for q in qa)],
              same_schedule_to_terminal=sum(q["first_changed_clock"] is None for q in qa),
              early_action_mismatches=sum(q["preclock_command_difference"] is not None for q in qa),
              early_sensor_mismatches=sum(any(v is not None for v in q["sensor_before_election"].values())for q in qa),
              exceptions=[dict(id=u["id"],seed=arm(u["tag"])[1],**{k:v for k,v in z.items() if k!="id"})for u,z in zip(A,qa)if not z["strict"]])
    return res


def all_pairs(rows,pilot):
    arms={arm(r["tag"])[::2] for r in rows}
    if pilot:
        a,b="reward_fixed_turn","reward_fixed_direct"
    elif any(mode=="magnitude" for mode,clock in arms):a,b="magnitude","magnitude_stop"
    else:a,b="turn","direct"
    candidates=[((a,"live"),(b,"live")),((a,"live"),("fixed","live")),((b,"live"),("fixed","live")),
                (("fixed","live"),("conventional","live")),((a,"live"),("conventional","live"))]
    for m in (a,b):
        candidates.extend([((m,"live"),(m,s)) for s in ("donor","at10","rotated","source_mean","source_shuffle","opposite")])
        candidates.extend([((m,"opposite"),(m,s))for s in ("donor","at10")])
        if pilot:candidates.extend([((m,"live"),(a,s))for s in ("at6","at10")])
    return list(dict.fromkeys(pair for pair in candidates if set(pair)<=arms))


def evaluate(group,top,logs,mode=True,full=False):
    rows=list(audit(group,top,logs,full).values())
    if not rows:return
    tags=sorted({r["tag"]for r in rows});seeds=sorted({arm(t)[1]for t in tags})
    stats={t:{exposure:totals([r for r in rows if r["tag"]==t and (not cond or r["exposure"]==cond)])
               for exposure,cond in (("all",None),("familiar","familiar"),("long","withheld_long"))} for t in tags}
    pairs={}
    for a,b in all_pairs(rows,group.name=="pilot"):
        name=".".join(a)+"__"+".".join(b)
        paired={}
        conditions={"pooled":lambda r:True,"familiar":lambda r:r["exposure"]=="familiar","long":lambda r:r["exposure"]=="withheld_long"}
        for seed in seeds:conditions["seed"+str(seed)]=lambda r,s=seed:arm(r["tag"])[1]==s
        for label,cond in conditions.items():
            rr=compare(group,rows,a,b,cond,mode and label=="pooled")
            if rr:paired[label]=rr
        pairs[name]=paired
    write(group/"scores.json",dict(completed=len(rows),tasks=len({(r["suite"],r["task"])for r in rows}),
        physical_controls=sum(r["steps"]for r in rows),actual_queries=sum(r["calls"]for r in rows),
        tags=stats,pairs=pairs,locks={t:digest(group/"locks"/(t+".json"))for t in tags},
        raw={r["path"]:r["sha256"]for r in rows},cases=[{k:r[k]for k in ("id","tag","path","success","steps","calls","grasp","lift","first_grasp","first_lift","start")} for r in rows]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--full",action="store_true")
    p.add_argument("--quick",action="store_true");p.add_argument("--subset",type=str)
    a=p.parse_args();logs=index(a.root)
    for directory in sorted(a.root.rglob("trials")):
        if a.subset and a.subset!=str(directory.parent.relative_to(a.root)):continue
        evaluate(directory.parent,a.root,logs,not a.quick,a.full)
