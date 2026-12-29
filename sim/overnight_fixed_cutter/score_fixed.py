"""Audit whether the same fixed cutoff becomes useful by moving only its mixer."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"overnight_recovery_credit"))
from equal_budget import inputs
from prepare import sha,save


def paired(a,b,tasks):
    diff=a-b
    means=np.array([diff[tasks==t].mean() for t in sorted(set(tasks))])
    boot=np.random.default_rng(192).choice(means,(10000,len(means))).mean(1)
    return dict(n=len(a),a=int(a.sum()),b=int(b.sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                difference=float(means.mean()),task_interval=np.quantile(boot,[.025,.975]).tolist())


def score(root,cohort):
    folder=root/"fixed_cutter";lock=json.loads((folder/"prediction_lock.json").read_text())
    assert sha(folder/"protocol.json")==lock["protocol"] and len(lock["fits"])==18
    rows,goals,dep=inputs(root,cohort)
    ids=[r["id"] for r in rows]; tasks=np.asarray([r["task"] for r in rows]);conditions=[r["mode"] for r in rows]
    advantage=goals[:,1]-goals[:,0];uy={};bend={};by_fit={};switches={}
    for name,digest in lock["fits"].items():
        p=folder/"fits"/name;assert sha(p)==digest
        d=json.loads(p.read_text());k=d["rule"]+"/"+d["training"];indices={i:n for n,i in enumerate(d["ids"])}
        ix=[indices[i] for i in ids];assert len(ix)==len(set(ix))
        uy.setdefault(k,[]).append(np.asarray(d["prediction"])[ix]);bend.setdefault(k,[]).append(np.asarray(d["bend"])[ix])
        by_fit[name]=dict(solved=int(np.where(np.asarray(d["prediction"])[ix]>0,goals[:,1],goals[:,0]).sum()),
                          source_median=d["source_median"],source_scale=d["source_scale"])
    for k in uy:uy[k]=np.mean(uy[k],axis=0);bend[k]=np.mean(bend[k],axis=0)
    for k in ("turn/adapted","direct/adapted"):uy["reference/"+k]=dep[k]
    grouped=defaultdict(list)
    for i,(t,c) in enumerate(zip(tasks,conditions)):grouped[t,c].append(i)
    assert len(grouped)==45
    choices={};arms={};summaries={}
    import hashlib
    for mode in ("positive","cell_half"):
        choices[mode]={};arms[mode]={}
        for name,u in uy.items():
            pick=u>0
            if mode=="cell_half":
                pick=np.zeros(len(rows),bool)
                for cell in grouped.values():
                    ordered=sorted(cell,key=lambda i:(-u[i],hashlib.sha256(ids[i].encode()).hexdigest()))
                    pick[ordered[:len(cell)//2]]=True
            choices[mode][name]=pick;arms[mode][name]=np.where(pick,goals[:,1],goals[:,0])
        summaries[mode]={}
        for scope in ("all","familiar","heldout"):
            ix=np.array([scope=="all" or bool(r["heldout"])==(scope=="heldout") for r in rows])
            vs={};outcomes={}
            for name,choice in choices[mode].items():
                v=arms[mode][name];base=goals[:,0]
                expect=0.
                for cell in grouped.values():
                    allowed=[i for i in cell if ix[i]]
                    if allowed:expect+=base[allowed].sum()+choice[allowed].mean()*advantage[allowed].sum()
                result=paired(v[ix],base[ix],tasks[ix])
                outcomes[name]=dict(**result,calls=int(choice[ix].sum()),blind_expected=float(expect))
                if name.endswith("/true"):
                    part=name.split("/")[0]
                    for other in (part+"/intact",part+"/exchanged","reference/direct/adapted"):
                        vs[name+" vs "+other]=paired(v[ix],arms[mode][other][ix],tasks[ix])
            summaries[mode][scope]=dict(n=int(ix.sum()),outcomes=outcomes,contrasts=vs)
    for kind in ("angle","signed"):
        orig=kind+"/intact";trained=kind+"/true";shuffled=kind+"/exchanged"
        by_outcome={}
        for effect,meaning in ((1,"retry_helped"),(-1,"retry_spoiled"),(0,"both_same")):
            m=advantage==effect
            by_outcome[meaning]=dict(n=int(m.sum()),**{name:dict(mean_bend=float(bend[name][m].mean()),mean_utility=float(uy[name][m].mean()))
                for name in (orig,trained,shuffled)}) if m.any() else dict(n=0)
        switches[kind]=dict(changed_actions_vs_intact=int((choices["positive"][orig]!=choices["positive"][trained]).sum()),
                            changed_actions_vs_exchanged=int((choices["positive"][shuffled]!=choices["positive"][trained]).sum()),by_real_branch_advantage=by_outcome)
    result=dict(protocol=lock["protocol"],source_target_check=json.loads((folder/"target_audit.json").read_text()),
                cohort=cohort,actual_conditions=len(rows),scores=summaries,mixer_changes=switches,by_fit=by_fit)
    save(folder/(cohort+".json"),result)
    return result


if __name__=="__main__":
    r=Path(sys.argv[1]);s=score(r,sys.argv[2])
    if sys.argv[2]=="fresh":
        f=r/"fixed_cutter"
        save(f/"verified.json",dict(producer=sha(f/"producer.sha256"),locked_predictions=sha(f/"prediction_lock.json"),
                                   original=sha(f/"original.json"),fresh=sha(f/"fresh.json"),actual_fresh_cases=90))
    for mode in s["scores"]:print(mode,{k:(v["a"],v["calls"]) for k,v in s["scores"][mode]["all"]["outcomes"].items()})

