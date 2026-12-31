"""Fit prespecified comparison heads for shared-position and source imitation transfer."""
from pathlib import Path
import numpy as np

from features import ReturnModel,PENALTIES
from runtime import pack,unpack
from protocol import save,sha

VIEWS={"latest":("latest","relative"),"history":("history","relative"),"turn":("turn","relative"),
       "common_turn":("turn","common"),"static_turn":("turn","static")}


def inputs(x,info,name):
    kind,view=VIEWS[name]
    return kind,dict(x,z_obs=info[view])


def train(path,xa,xb,za,zb,ya,yb,methods,options):
    path=Path(path);path.mkdir(exist_ok=True,parents=True);archive={};report={}
    for name in methods:
        kind,a=inputs(xa,za,name);_,b=inputs(xb,zb,name)
        report[name]={}
        for col,option in enumerate(options):
            trace=[];fits=[]
            for penalty in PENALTIES:
                model=ReturnModel(kind,penalty).fit(a,ya[:,col]);pred=model.predict(b)
                loss=float(np.mean((pred-yb[:,col])**2))
                trace.append([penalty,loss]);fits.append((loss,-penalty,model,pred))
            loss,_,best,pred=min(fits,key=lambda v:(v[0],v[1]))
            g=name+"__"+option+"__"
            for k,v in pack(best).items():archive[g+k]=v
            qs={f"price{pct}":float(np.quantile(pred,1-pct/100)) for pct in (25,50,75)}
            for k,v in qs.items():archive[g+k]=v
            report[name][option]=dict(l2=best.penalty,validation_mse=loss,sweep=trace,prices=qs)
    weight=path/"weights.npz"
    with weight.with_suffix(".part").open("wb") as f:np.savez_compressed(f,**archive)
    weight.with_suffix(".part").replace(weight)
    save(path/"model_lock.json",dict(sha256=sha(weight),train=len(xa["tick"]),validation=len(xb["tick"]),
         choices=report),True)
    return report


def score(weights,x,info,name,option):
    kind,x=inputs(x,info,name)
    model=unpack(weights,name,option);model.method=kind
    return model.predict(x)
