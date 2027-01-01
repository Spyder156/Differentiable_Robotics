"""Grade pre-locked choices using genuine native terminal outcomes and actual compute."""
import argparse
from pathlib import Path
from math import comb
import numpy as np

from data import read, reward_rows
from features import METHODS, top
from protocol import OPTIONS, sha, save


class Paired:
    def __init__(self, groups):
        self.unique,self.assignment=np.unique(groups,return_inverse=True)
        rng=np.random.default_rng(369145)
        self.draw=rng.integers(len(self.unique),size=(5000,len(self.unique)))
        self.counts=np.bincount(self.assignment)

    def differences(self,selection,baseline):
        d=selection-baseline
        sums=np.bincount(self.assignment,weights=d,minlength=len(self.unique))
        boot=sums[self.draw].sum(1)/self.counts[self.draw].sum(1)
        pos=int((sums>0).sum());neg=int((sums<0).sum());non=pos+neg
        p=min(1.,2*sum(comb(non,j) for j in range(min(pos,neg)+1))/2**non) if non else 1.
        return dict(gains=int(np.sum(d>0)),losses=int(np.sum(d<0)),change=float(d.mean()),
                    interval=np.quantile(boot,[.025,.975]).tolist(),positive_tasks=pos,negative_tasks=neg,task_sign_p=p)


def auroc(labels,scores):
    labels=np.asarray(labels,bool)
    if not labels.any() or labels.all(): return None
    d=np.asarray(scores)[labels,None]-np.asarray(scores)[None,~labels]
    return float((np.sum(d>0)+.5*np.sum(d==0))/d.size)


def grade(root, part="test"):
    d=root/part;decision=read(d/"decisions.json");dl=read(d/"decision_lock.json")
    assert sha(d/"decisions.json")==dl["sha256"]
    assert sha(root/"models/weights_lock.json")==dl["weights_lock"]
    rewards=reward_rows(d/"rewards.json")
    ids=np.asarray(decision["ids"]);rows=[rewards["rows"][i] for i in ids];n=len(rows)
    assert len(ids)==len(rewards["rows"]) and set(ids)==set(rewards["rows"])
    strict=np.array([r["strict"] and r["reached"] for r in rows]);reached=np.array([r["reached"] for r in rows])
    assert np.array_equal(ids[reached],decision["observed"])
    groups=np.array([r["group"] for r in rows]);suites=np.array([r["suite"] for r in rows]);y=np.array([r["goals"] for r in rows],int)
    metrics={k:np.array([r[k] for r in rows],int) for k in ("steps","pi_calls","passes","inspections")}
    choices={k:np.asarray(v,int) for k,v in decision["choices"].items()}
    # The score order is frozen before endpoints. Reapply its deterministic ordering
    # within the sensor/physical parity mask so each method spends exactly the same
    # number of interventions there, even if native numerical parity drops a row.
    ix=np.flatnonzero(reached);scores={}
    for method in METHODS:
        for arm,option in enumerate(OPTIONS,1):
            scores[method,option]=np.full(n,np.nan)
            scores[method,option][ix]=decision["scores"][method][option]
            if not strict.any():continue
            subset=np.flatnonzero(strict)
            a=np.zeros(n,int);a[subset]=arm*top(scores[method,option][subset],ids[subset],.5)
            choices["strict_rank/"+option+"/"+method+"/50"]=a
    panels={"all_registered":np.ones(n,bool),"reached":reached,"strict":strict,
            "new_short_strict":strict&(suites!="10"),"long_strict":strict&(suites=="10")}
    result=dict(protocol=sha(root/"protocol.json"),decision_lock=sha(d/"decision_lock.json"),rewards=sha(d/"rewards.json"),panels={})
    for name,mask in panels.items():
        ii=np.flatnonzero(mask)
        if not len(ii):continue
        cluster=Paired(groups[ii]);normal=y[ii,0];report={}
        for key,treatment in choices.items():
            take=treatment[ii];value=y[ii,take]
            report[key]=dict(goals=int(value.sum()),interventions=int((take!=0).sum()),
                extra_pass=int((take==1).sum()),refresh=int((take==2).sum()),**cluster.differences(value,normal),
                cost={k:int(mat[ii,take].sum()) for k,mat in metrics.items()})
        strata={}
        for arm,option in enumerate(OPTIONS,1):
            strict_key="strict_rank" if name=="strict" else "rank"
            g=choices[f"{strict_key}/{option}/turn/50"];v=choices[f"{strict_key}/{option}/latest/50"]
            if mask is strict:assert (g[ii]!=0).sum()==(v[ii]!=0).sum()==int(np.floor(len(ii)*.5+.5))
            labels=y[ii,arm]-normal
            reliability={}
            for m in METHODS:
                s=scores[m,option][ii];ok=np.isfinite(s);delta=labels[ok];s=s[ok];discordant=delta!=0
                reliability[m]=dict(rescue_auc=auroc(delta>0,s),gain_vs_harm_auc=auroc(delta[discordant]>0,s[discordant]),
                                    mse=float(((s-delta)**2).mean()) if len(s) else None)
            strata[option]=dict(support={"gains":int((labels>0).sum()),"harm":int((labels<0).sum()),"ties":int((labels==0).sum())},
                turn_vs_direct_50=cluster.differences(y[ii,g[ii]],y[ii,v[ii]]),different_allocations=int((g[ii]!=v[ii]).sum()),reliability=reliability)
        per_task={}
        for grp in sorted(set(groups[ii])):
            jj=ii[groups[ii]==grp];per_task[grp]=dict(n=len(jj),goals=y[jj].sum(0).tolist())
        result["panels"][name]=dict(n=len(ii),tasks=len(per_task),per_task=per_task,
            physical_goals=y[ii].sum(0).tolist(),best_any_measured=int(y[ii].max(1).sum()),
            pairwise=strata,policies=report)
    save((root if part=="test" else d)/"results.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--part",choices=("test","disturbed"),default="test");a=p.parse_args();grade(a.root,a.part)
