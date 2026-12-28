"""After all six fits are frozen, audit ordered command quality on untouched task demonstrations."""
from pathlib import Path
import json
import sys

import numpy as np
import torch


@torch.inference_mode()
def evaluate(study,data,root):
    sys.path.insert(0,str(root/"inputs"));sys.path.insert(0,str(study/"code"))
    from run import weights
    from fit import DualBank
    from train_actor import Actor,language
    from policy import K
    lock=json.loads((study/"native_lock.json").read_text())
    actors=weights(study,lock);lang=language(data.parent)
    rows=json.loads((data/"design.json").read_text())["splits"]["unseen"]
    bank=DualBank(data.parent,rows);tests=list(torch.arange(0,bank.bank.n,31,device="cuda").split(96))
    out={}
    for seed in (11,22):
        baseline=Actor().eval().cuda();baseline.load_state_dict(torch.load(root/"inputs"/f"ema_{seed}.pt",weights_only=True,map_location="cuda"))
        for label in ("trained_ema_ema","trained_ema_raw","trained_raw_raw","original_ema_ema","original_ema_raw"):
            source,arm,jaw=label.split("_");net=actors[f"{arm}_{jaw}_{seed}"] if source=="trained"else baseline
            tasklog={}
            for indices in tests:
                raw,ema,q,prev,task,a,_,valid=bank.index(indices);z={"ema":ema,"raw":raw};goal=lang[task]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    h=net.observe(torch.cat([z[arm],z[jaw]]),torch.cat([q,q]),torch.cat([prev,prev]),torch.cat([goal,goal]))
                    pred,_,_=net.plan(h)
                x,y=pred.float().chunk(2)
                pred=torch.cat([x[:,:,:6],y[:,:,6:]],-1)
                actual=net.native(pred);norm=(a-net.am)/net.astd
                for tt in task.unique().tolist():
                    idx=task==tt
                    record=tasklog.setdefault(tt,dict(windows=0,twenty_valid=0,ten_valid=0,normalized_l1_sum=0.,native_arm_sum=0.,jaw_disagreement=0,closing_slots=0,opening_slots=0,closing_misses=0,opening_misses=0))
                    record["windows"]+=int(idx.sum())
                    V=valid[idx];record["twenty_valid"]+=int(V.sum())
                    record["normalized_l1_sum"]+=float(((pred[idx]-norm[idx]).abs().mean(-1)*V).sum())
                    V=V[:,:10];A=a[idx,:10];P=actual[idx,:10]
                    record["ten_valid"]+=int(V.sum());record["native_arm_sum"]+=float(((P[:,:,:6]-A[:,:,:6]).abs().mean(-1)*V).sum())
                    mismatch=(P[:,:,6]!=A[:,:,6])&V;record["jaw_disagreement"]+=int(mismatch.sum())
                    prior=torch.cat([prev[idx,-1:,6],A[:,:-1,6]],1);closed=A[:,:,6]>0
                    close=closed&(prior<=0)&V;opened=(~closed)&(prior>0)&V
                    for kind,mask in [("closing",close),("opening",opened)]:
                        record[kind+"_slots"]+=int(mask.sum());record[kind+"_misses"]+=int((mismatch&mask).sum())
            def summary(r):
                return dict(normalized_l1=r["normalized_l1_sum"]/r["twenty_valid"],native_arm_mae=r["native_arm_sum"]/r["ten_valid"],
                            gripper_error=r["jaw_disagreement"]/r["ten_valid"],**r)
            total={k:sum(v[k]for v in tasklog.values())for k in next(iter(tasklog.values()))}
            out[f"{label}_{seed}"]=dict(total=summary(total),tasks={str(k):summary(v)for k,v in tasklog.items()})
    print(json.dumps(dict(canonical_source="Original 379 withheld task demonstrations, complete disjoint episodes, global stride 31 and original valid-tail mask. Independent batched single-proposal offline score after all fitting. Twenty-step normalized action L1, first-ten native clipped arm and binary gripper metrics. Closing/opening count refers to an actual native sign transition in the evaluated windows, not to all transitions across the corpus.",episodes=len(rows),ticks=bank.bank.n,results=out),indent=2))
if __name__=="__main__":
    root=Path(sys.argv[1]);evaluate(root/"joint_fit",Path(sys.argv[2]),root)
