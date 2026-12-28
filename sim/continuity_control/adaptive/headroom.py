"""Evaluate real alternative frozen ACT proposals on the exact same held-out source histories."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from torch.nn import functional as F
from fit import Bank,atomic,digest
from gate import InnovationGate

GRID=(0.,.05,.15,.35,.65,1.)
@torch.inference_mode()
def measure(root,data,assets):
    sys.path.insert(0,str(root/'inputs'));from policy import Actor
    out=root/'adaptive';bank=Bank(data,assets);idx=bank.val();results={}
    for seed in (11,22):
        actor=Actor().eval().cuda();actor.load_state_dict(torch.load(root/'inputs'/f'ema_{seed}.pt',map_location='cuda',weights_only=True))
        preds={};native={};cuts={};source_tags=[];gs={}
        for k in ('constant','visual','sensor'):
            p=out/'models'/f'{k}_{seed}.pt';g=InnovationGate().cuda().eval();g.load_state_dict(torch.load(p,map_location='cuda',weights_only=True));gs[k]=g
        modes=[f'{v:g}'for v in GRID]+['constant','visual','sensor']
        for j in range(0,len(idx),48):
            batch=idx[j:j+48];X,lang,truth=bank.batch(batch);x,e,_,q,_,pr=X;source_tags.extend((q[:,-1,6]-q[:,-1,7]).abs().cpu().tolist())
            for mode in modes:
                if mode in gs:beta=gs[mode](*X,mode)
                else:beta=float(mode)
                z=x if mode=='1' else e if mode=='0' else e+beta*(x-e)
                with torch.autocast('cuda',dtype=torch.bfloat16):h=actor.observe(z.half().float(),q,pr,lang);p=actor.plan(h)[0][:,:10].float()
                target=(truth[:,:,:6]-actor.am[:6])/actor.astd[:6]
                arms=F.smooth_l1_loss(p[:,:,:6],target,reduction='none').mean((1,2));jaw=F.binary_cross_entropy_with_logits((p[:,:,6]*actor.astd[6]+actor.am[6])*5.,(truth[:,:,6]>0).float(),reduction='none').mean(1);cost=.8*arms+.2*jaw
                deployed=actor.native(p);mae=(deployed-truth).abs().mean((1,2))
                preds.setdefault(mode,[]).extend(cost.cpu().tolist());native.setdefault(mode,[]).extend(mae.cpu().tolist())
        metadata={};tasks=np.array([i[2]for i in idx])
        for kind,dd in [('training_loss',preds),('deployed_command_mae',native)]:
            matrix=np.array([dd[f'{v:g}']for v in GRID]).T;oracle=matrix.min(1);constant=np.asarray(dd['constant']);gain=constant-oracle;best=np.argmin(matrix,axis=1);rng=np.random.default_rng(4425);shuffled=best.copy()
            for task in np.unique(tasks):wh=np.flatnonzero(tasks==task);shuffled[wh]=rng.permutation(best[wh])
            gap=matrix[:,0]-matrix[:,-1]
            metadata[kind]=dict(grid=GRID,means={k:float(np.mean(v))for k,v in dd.items()},per_window_oracle=float(oracle.mean()),best_counts=np.bincount(best,minlength=len(GRID)).tolist(),gain_over_source_selected_constant=float(gain.mean()),task_shuffled_oracle=float(matrix[np.arange(len(best)),shuffled].mean()),fraction_full_fast_strictly_better_than_ema=float((gap>0).mean()),fraction_full_fast_strictly_worse_than_ema=float((gap<0).mean()),intervals=[]) 
        results[str(seed)]=metadata
        np.savez_compressed(out/f'headroom_{seed}.npz',source_indices=np.array(idx),source_jaw=source_tags,grid=GRID,methods=modes,objective=np.stack([preds[k]for k in modes]),native_mae=np.stack([native[k]for k in modes]))
    atomic(out/'headroom.json',dict(validation_windows=len(idx),validation_episodes=len(bank.parts['validation']),uses_future='The oracle uses the actual next ten demonstrated commands to select a mixing value for each query. It is an unattainable imitation-loss reference, distinct from task completion or a learned native controller.',seeds=results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();measure(a.root,a.data,a.assets)
