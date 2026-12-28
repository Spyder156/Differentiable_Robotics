"""Fit one unpaired observer per seed with entire physical label histories permuted inside equal-command groups."""
import collections,json,time
import numpy as np
import torch
from bank import R
from packed_bank import Bank
from train import train
def permute(bank,seed,uniform=False):
    rng=np.random.default_rng(seed)
    donor=np.arange(bank.N)
    for _,ids in sorted(bank.groups.items()):
        ids=np.asarray(ids);order=rng.permutation(len(ids));rot=int(rng.integers(1,len(ids))) if len(ids)>1 else 0
        if uniform:
            donor[ids]=ids[order]
        else:
            donor[ids[order]]=ids[np.roll(order,rot)]
    d=bank.data
    for key in ("grasp","held","lost"):
        a=d[key].clone()
        for i,j in enumerate(donor):
            # Label-only matched rerouting at native tape time; sensory histories stay untouched.
            t=bank.ticks[i,:bank.lengths[i]];ticks=bank.ticks[j,:bank.lengths[j]];idx=np.searchsorted(ticks,t,side="right")-1;idx=idx.clip(0,len(ticks)-1)
            d[key][i,:len(t)]=a[j,torch.as_tensor(idx,device=bank.device)]
    d["outcome"]=d["outcome"][torch.as_tensor(donor,device=bank.device)].clone();bank.outcomes=bank.outcomes[donor].copy()
    return donor
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--uniform",action="store_true");cfg=ap.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    for seed in (11,22,33):
        tr=Bank("train","cuda");val=Bank("validation","cuda");p=permute(tr,20291+seed,cfg.uniform);q=permute(val,20391+seed,cfg.uniform)
        out=R/("observers_permuted" if cfg.uniform else "observers_shuffled");out.mkdir(exist_ok=True)
        np.savez_compressed(out/("donors_s%d.npz"%seed),train_ids=[r["id"] for r in tr.rows],train_donor=p,validation_ids=[r["id"] for r in val.rows],validation_donor=q)
        train("causal_all",seed,tr,val,1200,unpaired=True,directory=out)
