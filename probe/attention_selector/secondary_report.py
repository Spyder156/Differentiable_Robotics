"""Compare provider-matched, source-frozen utility estimates on the same observed native forks."""
import argparse
from pathlib import Path
import numpy as np

from data import read
from protocol import OPTIONS,OUT,sha,save
from features import top
from score import Paired,auroc
from donor import grade as donor_grade


def run(root,part):
    folder=root/part;lock=read(folder/"all_choices_lock.json");base=read(folder/"decisions.json")
    assert lock["primary"]==sha(folder/"decision_lock.json")
    records={s:read(folder/(s+"_decisions.json")) for s in ("time","imitation")}
    for s in records:assert lock["secondary"][s]["choices"]==sha(folder/(s+"_decisions.json"))
    rows=read(folder/"rewards.json")["rows"];ids=np.asarray(base["ids"]);mask=np.array([rows[k]["strict"] and rows[k]["reached"] for k in ids])
    reached=np.array([rows[k]["reached"] for k in ids]);assert np.array_equal(ids[reached],base["observed"])
    y=np.array([rows[k]["goals"] for k in ids]);groups=np.array([rows[k]["group"] for k in ids]);suites=np.array([rows[k]["suite"] for k in ids])
    metrics={k:np.array([rows[i][k] for i in ids]) for k in ("pi_calls","passes","inspections","steps")}
    result={};cohorts={"strict":mask,"all":np.ones(len(ids),bool),"short":mask&(suites!="10"),"long":mask&(suites=="10")}
    if part=="disturbed":
        exposures={c["id"]:c for c in read(folder/"enrolled.json")}
        for sign in (-1,0,1):cohorts[f"pulse{sign:+d}"]=mask&np.array([exposures[i]["pulse"]==sign for i in ids])
    for name,include in cohorts.items():
        use=np.flatnonzero(include);data={}
        if not len(use):continue
        cluster=Paired(groups[use])
        def vector(vals):
            s=np.full(len(ids),np.nan);s[reached]=vals;return s
        for a,option in enumerate(OPTIONS,1):
            selections={};scores={}
            for m in ("turn","latest","history","bend","planned_turn","robot_plan","schedule"):
                scores["return/"+m]=vector(base["scores"][m][option])
                selections["return/"+m]=np.array(base["choices"][f"rank/{option}/{m}/50"])
            for family,rec in records.items():
                for k,v in rec["scores"].items():
                    m,c=k.split("/")
                    if c!=option:continue
                    # Identical held score ordering and identical strict cohort determine the compared action.
                    scores[family+"/"+m]=vector(v);selections[family+"/"+m]=np.array(rec["choices"][f"rank/{option}/{m}/50"])
            if name=="strict":
                for k,s in scores.items():
                    take=np.zeros(len(ids),int);take[use]=a*top(s[use],ids[use],.5);selections[k]=take
            direct=selections["return/latest"];standard=selections["return/turn"];out={}
            for key,selected in selections.items():
                actions=selected[use];goals=y[use,actions];raw=scores[key][use];target=y[use,a]-y[use,0]
                valid=np.isfinite(raw);rescuable=(y[use,0]==0)&valid;endangered=(y[use,0]==1)&valid
                out[key]=dict(goals=int(goals.sum()),spent=int(np.sum(actions!=0)),against_direct=cluster.differences(goals,y[use,direct[use]]),
                    against_relative_turn=cluster.differences(goals,y[use,standard[use]]),against_carry=cluster.differences(goals,y[use,0]),
                    rescue_among_baseline_failures_auc=auroc(target[rescuable]>0,raw[rescuable]),
                    harm_among_baseline_success_auc=auroc(target[endangered]<0,-raw[endangered]),
                    rescues_acquired=int(np.sum((target==1)&(actions==a))),harms_acquired=int(np.sum((target==-1)&(actions==a))),
                    additional_foundation_queries=int(metrics["pi_calls"][use,actions].sum()-metrics["pi_calls"][use,0].sum()))
            data[option]=dict(reached=int(reached[use].sum()),strict=int(mask[use].sum()),goals=y[use].sum(0).tolist(),
                eligible_rescues=int(np.sum(y[use,a]>y[use,0])),eligible_harms=int(np.sum(y[use,a]<y[use,0])),
                ties=int(np.sum(y[use,a]==y[use,0])),policies=out)
        result[name]=dict(n=len(use),tasks=len(set(groups[use])),options=data)
    out=folder/"secondary_results.json"
    save(out,dict(decision_lock=sha(folder/"all_choices_lock.json"),part=part,rewards=sha(folder/"rewards.json"),cohorts=result))
    donor_grade(root,part)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=OUT);p.add_argument("--part",default="test");a=p.parse_args();run(a.root,a.part)
