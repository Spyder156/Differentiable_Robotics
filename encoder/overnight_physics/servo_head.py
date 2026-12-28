"""Fit a source-only two-image physical readout and choose among fixed native motor effects."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from data import Dataset
from motion import Motion
from streams import write,digest,wait


def load(root,method,seed):
    path=root/"results/models"/f"{method}_{seed}.pt"
    ck=torch.load(path,map_location="cuda",weights_only=True)
    assert ck["method"]==method
    model=Motion(method).cuda().eval();model.load_state_dict(ck["motion"])
    return model


def projection():
    return torch.randn(17*32,144,device="cuda",generator=torch.Generator(device="cuda").manual_seed(99377))/(17*32)**.5


def feature(initial,static,goal,R):
    a=(goal-static).flatten(-2)@R
    b=(initial-static).flatten(-2)@R[:,:48]
    context=initial.flatten(-2)@R[:,:64]
    return torch.cat([a,b,context],-1)


def singleton(model,x):
    shape=x.shape[:-2]
    xx=x.reshape(-1,1,17,32);n=len(xx)
    z=model(xx,xx.new_zeros(n,1,8,7),torch.zeros(n,1,8,device=xx.device,dtype=torch.bool),xx.new_zeros(n,1))
    return z[:,0].reshape(*shape,17,32)


@torch.inference_mode()
def examples(ds,m,indices,horizon,view=0):
    R=projection();rows=[];labels=[]
    for j in range(0,len(indices),12):
        ids=indices[j:j+12];w=ds.fork_batch(ids,horizon,view)
        current=m(w["x"][:,0,:4],w["u"][:,0,:4],w["mask"][:,0,:4],w["sec"][:,0,:4])[:,-1]
        single=singleton(m,w["initial"]);goal=singleton(m,w["end"])
        rows.append(feature(current[:,None].expand_as(goal),single[:,None].expand_as(goal),goal,R));labels.append(w["delta_q"]*1000)
    return torch.cat(rows),torch.cat(labels)


def ridge(x,y,lam):
    x=x.reshape(-1,x.shape[-1]);y=y.reshape(-1,y.shape[-1])
    mu=x.mean(0);sd=x.std(0).clamp_min(.002);ym=y.mean(0);xn=(x-mu)/sd
    b=torch.linalg.solve(xn.T@xn+float(lam)*len(x)*torch.eye(xn.shape[1],device=x.device),xn.T@(y-ym))
    return dict(mu=mu,sd=sd,ym=ym,b=b)


def predict(x,m):
    return (x-m["mu"])/m["sd"]@m["b"]+m["ym"]


def choices(est,effects):
    weight=est.new_tensor([1,1,1,.5])
    return ((est.unsqueeze(-2)-effects)*weight).square().sum(-1).argmin(-1)


def fit(root,ds,method,seed):
    out=root/"results/servo/heads";out.mkdir(exist_ok=True,parents=True)
    side=out/f"{method}_{seed}.json"
    if side.exists():return
    m=load(root,method,seed)
    best=[];history=[]
    for horizon in (4,8):
        x,y=examples(ds,m,ds.fork_groups["train"],horizon)
        v,q=examples(ds,m,ds.fork_groups["validation"],horizon)
        effects=y.mean(0)
        cand=[]
        for lam in (.0003,.003,.03,.3):
            head=ridge(x,y,lam);est=predict(v,head);a=choices(est,effects)
            reached=q[torch.arange(len(q),device=q.device)[:,None],a]
            err=(reached-q)*q.new_tensor([1,1,1,.5]);joint=float(err.norm(dim=-1).mean())
            pred_err=float(((est-q)*q.new_tensor([1,1,1,.5])).norm(dim=-1).mean())
            cand.append((joint+.1*pred_err,lam,joint,pred_err,head))
        i=min(range(len(cand)),key=lambda j:cand[j][0])
        best.append(dict(head={k:v.cpu() for k,v in cand[i][4].items()},effects=effects.cpu()))
        history.append(dict(horizon=horizon,selection=cand[i][1],source_grid=[z[:4] for z in cand]))
    dest=out/f"{method}_{seed}.pt";torch.save(dict(horizons=best,method=method,seed=seed,projection=projection().cpu()),dest)
    write(side,dict(method=method,seed=seed,source_validation=history,readout=digest(dest),camera=digest(root/"results/models"/f"{method}_{seed}.pt"),ntrain=192,nval=60))


def main(root,seed):
    wait(root/"results"/f"seed_{seed}_lock.json")
    ds=Dataset(root);arms=json.loads((root/"results"/f"seed_{seed}_lock.json").read_text())
    for name in arms:fit(root,ds,name,seed)
    dest=root/"results/servo"/f"source_lock_{seed}.json";out=root/"results/servo/heads"
    write(dest,dict(seed=seed,protocol=digest(root/"results/servo/protocol.json"),models=arms,heads={k:digest(out/f"{k}_{seed}.pt") for k in arms},code=digest(Path(__file__))))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,default=11);a=p.parse_args();torch.set_num_threads(1);main(a.root,a.seed)
