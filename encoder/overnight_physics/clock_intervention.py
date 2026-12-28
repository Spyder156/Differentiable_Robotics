"""Cross fitted source and inference time conventions over exactly the same held observations and weights."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from recorded_clock import RecordedDataset,paths,ARMS,SEEDS
from data import Dataset
from demo_audit import collect
from motion import Heads
from servo_head import load
from streams import digest,write,wait

@torch.inference_mode()
def run(root):
    alias,out=paths(root);wait(out/"fit_lock.json");data=Dataset(root);other=RecordedDataset.__new__(RecordedDataset);other.__dict__=data.__dict__.copy()
    R=torch.randn(544,32,device="cuda",generator=torch.Generator(device="cuda").manual_seed(915026))/544**.5;results={}
    for arm in ARMS:
        for seed in SEEDS:
            for fitted,scope in (("nominal",root),("recorded",alias)):
                tag=f"{arm}_{seed}";model=load(scope,arm,seed);head=Heads().cuda().eval();head.load_state_dict(torch.load(scope/"results/models"/(tag+".pt"),weights_only=True,map_location="cuda")["heads"])
                for inputclock,ds in (("nominal",data),("recorded",other)):
                    _,c,ep,ticks=collect(ds,model,head,"unseen","mixed",R);tasks=np.array([ds.rows[e]["task"] for e in ep])
                    y=c["target"];native=c["native"]-c["nref"]
                    val=[]
                    for t in sorted(set(tasks)):
                        ind=tasks==t;v=((c["dynamic"][ind,-1]).sum()/c["dref"][ind,-1].sum().clamp_min(1e-8)).item()
                        val.append([int(t),float((c["motor"][ind,:6]-y[ind,:6]).abs().mean()),float(((c["motor"][ind,6]>=0)==(y[ind,6]>.5)).float().mean()),1-v,float(native[ind,-1,:3].norm(dim=-1).mean()),float(native[ind,-1,3].abs().mean())])
                    results[tag+"_"+fitted+"_"+inputclock]=val
    p=out/"same_weight_clock.json";write(p,dict(variables=["task","standardized arm MAE","command sign","future visual R2 at sample8","future hand mm","future jaw mm"],cells=results,nominal=digest(root/"results/fit_lock.json"),recorded=digest(out/"fit_lock.json"),method="Identical fixed camera frames, applied action identities and ticks on all 379 excluded instruction demonstrations; fit convention × evaluation timestamp presentation. Frozen weights for both evaluation conventions."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
