"""Track what becomes distinguishable after an invisible friction or force intervention."""
import json
import numpy as np
import torch
from bank import Bank,R
from observer import Observer
from train import savejson,score,digest
from evaluate import compare

MODES=("causal_all","prefix_all","prefix_vision","prefix_state","last_all")
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out=R/"latency"
    out.mkdir(exist_ok=True)
    for split in ("newlayout","newtask"):
        b=Bank(split,"cuda")
        for ident in MODES:
            dest=out/(ident+"_"+split+".json")
            if dest.exists():continue
            fn=R/"models"/(ident+"_s11.pt")
            doc=torch.load(fn,weights_only=True,map_location="cpu")
            m=Observer(ident).cuda().eval();m.load_state_dict(doc["state"])
            cases={}
            arrays={}
            y=b.outcomes[np.arange(b.N),b.targets]
            for mode,key,on in (("slick","ref_close",-1),("slip","ref_grasp",3)):
                pairs=[]
                for gg in b.groups.values():
                    aa=next(i for i in gg if b.rows[i]["mode"]=="nominal")
                    bb=next(i for i in gg if b.rows[i]["mode"]==mode)
                    pairs.append([aa,bb])
                p=np.array(pairs)
                timing=[]
                for delta in range(-6,33,2):
                    elapsed=on+delta
                    pred=score(m,b,key,elapsed)
                    s=pred["score"]
                    t=b.events[key]+elapsed
                    available=(b.ticks[:,0]<=t)&(b.ticks[np.arange(b.N),b.lengths-1]+1>=t)
                    valid=p[available[p].all(1)]
                    res=compare(b,valid,y,s)
                    res.update(delta_native_ticks=delta,delta_ms=50*delta,max_pair_probability_gap=float(np.max(np.abs(s[valid[:,0]]-s[valid[:,1]]))) if len(valid) else None)
                    timing.append(res);arrays[mode+"_"+str(delta)]=s
                # Descriptive sustained criterion. Every point and coverage are reported, including points below the criterion.
                good=[v["concordance"] is not None and v["concordance"]>=.65 and v["cluster95"][0]>.5 for v in timing]
                first=next((timing[j]["delta_ms"] for j in range(len(good)-2) if good[j] and good[j+1] and good[j+2]),None)
                cases[mode]=dict(first_sustained_ms=first,curve=timing)
            np.savez_compressed(dest.with_suffix(".npz"),ids=[r["id"] for r in b.rows],**arrays)
            savejson(dest,dict(split=split,mode=ident,seed=11,sha256=digest(fn),timing=cases))
            print("Latency",split,ident,flush=True)
    (R/"latency.complete").touch()

if __name__=="__main__":main()
