"""Evaluate goal and current-camera dependence at the exact same issued retry budget."""
import json
import numpy as np
import torch
from fork_fit import ROOT,ARMS,ledger,analyze,credit,table


@torch.no_grad()
def main():
    output={};d=ROOT/'models'
    for src in ['raw','ema','inertia']:
        val,_=table(ROOT/'val_clean.npz',src);test,ids=table(ROOT/'test_clean.npz',src)
        for m in ARMS:
            cal=[credit.forecast(val,d/f'{src}_{m}_{s}.pt',m) for s in (11,22,33)]
            for treatment in ['swap_goal','initial_camera','source_mean_camera','no_proprio_history']:
                scores=[]
                for seed in (11,22,33):
                    p=d/f'{src}_{m}_{seed}.pt';x=test.clone()
                    if treatment=='swap_goal':x[:,:,-1]=1-x[:,:,-1]
                    if treatment=='initial_camera':x[:,:,:-16]=x[:,:1,:-16].clone()
                    if treatment=='source_mean_camera':x[:,:,:-16]=torch.load(p,weights_only=True)['mu'][:-16]
                    if treatment=='no_proprio_history':x[:,:,-16:-1]=torch.load(p,weights_only=True)['mu'][-16:-1]
                    scores.append(credit.forecast(x,p,m))
                output[f'{src}_{m}_{treatment}']=ledger(np.mean(scores,0),np.median(np.mean(cal,0)),ids)
    doc=dict(ids=ids,arms=output);(ROOT/'intervened_choices.json').write_text(json.dumps(doc))
    (ROOT/'interventions.json').write_text(json.dumps(analyze(doc)))
if __name__=='__main__':torch.set_num_threads(1);main()

