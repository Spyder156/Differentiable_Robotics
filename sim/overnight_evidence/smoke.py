"""Check every registered observer sensor/mask graph on source-only native examples before fitting."""
import json,torch,numpy as np
from bank import R,Bank
from observer import Observer,SPECS
from train import savejson
from evaluate import padding_check

torch.set_num_threads(1);torch.manual_seed(17)
b=Bank("train","cuda");ids=np.arange(min(8,b.N));end=b.time(ids,"decision");x,y=b.batch(ids,end);out={}
for k in SPECS:
    m=Observer(k).cuda().eval();n,o,h,r=m(*x,keep=True)
    assert n.shape==(len(ids),4) and r.shape==(len(ids),128) and torch.isfinite(n).all();(n.sum()+o.sum()).backward()
    leakage=padding_check(m,b);assert leakage<.002
    out[k]=dict(samples=len(ids),channels=n.shape[1],state=h.shape[1],grad=float(m.out.weight.grad.norm()),pad_error=leakage)
savejson(R/"smoke.json",out);print(out,flush=True)
