"""Seal every prospective single-event choice using only held sensor observations."""
import argparse
from pathlib import Path
import numpy as np

from data import load_observed, read, audit_splits
from features import METHODS, BUDGETS, top, hashes, online_budget
from protocol import sha, save, OPTIONS
from runtime import Selector


def seal(root,part="test"):
    models=root/"models";dest=root/part
    lock=read(models/"weights_lock.json");weights=models/"selector_weights.npz"
    assert sha(weights)==lock["weights_sha256"]
    x=load_observed(dest/"observed.npz")
    fit=load_observed(root/"fit/observed.npz");val=load_observed(root/"validation/observed.npz")
    audit_splits(fit,val,x)
    roster=read(dest/"enrolled.json");ids=np.asarray([c["id"] for c in roster]);use=np.asarray([c["reached"] for c in roster],bool)
    assert np.array_equal(ids[use],x["ids"])
    n=len(ids);index=np.flatnonzero(use);choices={};scores={}
    def add(key,a):
        assert len(a)==n and np.isin(a,(0,1,2)).all()
        choices[key]=a.astype(int).tolist()
    def reached(key,a):
        output=np.zeros(n,int);output[index]=a;add(key,output)
    for arm,option in enumerate(OPTIONS,1):
        reached("always/"+option,np.full(len(index),arm))
        for rate in BUDGETS:
            pct=str(int(rate*100));rank=top(np.zeros(len(index)),ids[use],rate,"blind-fixed-1")
            reached("/".join(("hash",option,pct)),arm*rank)
    add("carry",np.zeros(n))
    for method in METHODS:
        selector=Selector(weights,method);pred=selector.batch(x);scores[method]={}
        ps=np.stack([pred[o] for o in OPTIONS],1)
        both=np.column_stack([np.zeros(len(index)),ps]).argmax(1)
        reached("threeway/"+method,both)
        for arm,option in enumerate(OPTIONS,1):
            score=pred[option];scores[method][option]=score.tolist();prices=lock["methods"][method][option]["prices"]
            reached("/".join(("positive",option,method)),arm*(score>0))
            for rate in BUDGETS:
                pct=str(int(rate*100));price=prices[pct];all_scores=np.zeros(n);all_scores[index]=score
                reached("/".join(("rank",option,method,pct)),arm*top(score,ids[use],rate))
                reached("/".join(("threshold",option,method,pct)),arm*(score>price))
                add("/".join(("online",option,method,pct)),arm*online_budget(all_scores,ids,rate,price,use))
    save(dest/"decisions.json",dict(ids=ids.tolist(),observed=ids[use].tolist(),scores=scores,arms=["carry",*OPTIONS],choices=choices),True)
    save(dest/"decision_lock.json",dict(sha256=sha(dest/"decisions.json"),weights_lock=sha(models/"weights_lock.json"),
        sensors=sha(dest/"observed.npz"),enrollment=sha(dest/"enrolled.json"),registered=n,observed=len(index),rules=len(choices)),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--part",default="test");a=p.parse_args();seal(a.root,a.part)
