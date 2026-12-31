"""Predict blindly with shared-time, static-image and independently trained imitation heads."""
import argparse
from pathlib import Path
import numpy as np

from protocol import OPTIONS,sha,save
from data import read,load_observed
from features import BUDGETS,top,online_budget
from train_native_time import readtime
from secondary import VIEWS,score


def seal(root,part="test"):
    folder=root/part; x=load_observed(folder/"observed.npz");info=readtime(root,part)
    orig=read(folder/"decision_lock.json");assert orig["sensors"]==sha(folder/"observed.npz")
    primary=read(folder/"decisions.json");all_ids=np.asarray(primary["ids"]);reached=np.isin(all_ids,x["ids"])
    assert np.array_equal(all_ids[reached],x["ids"]) and np.array_equal(info["ids"],x["ids"])
    checkpoints={"time":root/"time_models","imitation":root/"imitation/models"}
    corresponding={}
    for family,path in checkpoints.items():
        options=OPTIONS if family=="time" else ("extra_pass",)
        methods=("common_turn","static_turn") if family=="time" else tuple(VIEWS)
        receipt=read(path/"model_lock.json");weight=path/"weights.npz";assert sha(weight)==receipt["sha256"]
        outcomes={};choices={}
        with np.load(weight,allow_pickle=False) as w:
            for m in methods:
                for option in options:
                    a=OPTIONS.index(option)+1;values=score(w,x,info,m,option)
                    prior=w[m+"__"+option+"__price50"]
                    all_values=np.zeros(len(all_ids));all_values[reached]=values
                    outcomes[m+"/"+option]=values.tolist()
                    for fraction in BUDGETS:
                        pct=str(int(fraction*100));prefix=f"{option}/{m}/{pct}"
                        projected=top(values,x["ids"],fraction)
                        decisions=np.zeros(len(all_ids),int);decisions[reached]=a*projected
                        choices["rank/"+prefix]=decisions.tolist()
                        price=float(w[m+"__"+option+"__price"+pct])
                        choices["online/"+prefix]=(a*online_budget(all_values,all_ids,fraction,price,reached)).tolist()
                        val=np.zeros(len(all_ids),int);val[reached]=a*(values>price);choices["threshold/"+prefix]=val.tolist()
                    v=np.zeros(len(all_ids),int);v[reached]=a*(values>0);choices["positive/"+option+"/"+m]=v.tolist()
        f=folder/(family+"_decisions.json");save(f,dict(ids=all_ids.tolist(),observed=x["ids"].tolist(),scores=outcomes,choices=choices),True)
        corresponding[family]={"choices":sha(f),"weights":sha(path/"model_lock.json")}
    save(folder/"all_choices_lock.json",dict(primary=sha(folder/"decision_lock.json"),secondary=corresponding,
        sensors=sha(folder/"observed.npz"),shared_position_features=sha(folder/"time_features.npz"),
        position_protocol=sha(root/"secondary_protocol.json"),count=len(all_ids),reached=int(reached.sum())),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--part",default="test");args=p.parse_args();seal(args.root,args.part)
