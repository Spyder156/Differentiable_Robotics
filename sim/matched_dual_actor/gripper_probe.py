"""Isolate the measured fingers and previously applied jaw command on the same real expert histories."""
import argparse
from pathlib import Path
import numpy as np
import torch

from model import ActorPolicy,FIRST,LAST,HISTORY
from train import Demos,write,sha


@torch.inference_mode()
def run(root):
    bank=Demos(root/'data')
    valid=bank.eligible['validation'];valid=valid[(valid-bank.low[valid])%20==0]
    splits=bank.offsets[1:]
    results={}
    for ck in sorted((root/'models').glob('*.pt')):
        dest=root/'gripper'/ck.with_suffix('.json').name
        if dest.exists():continue
        m=ActorPolicy.load(ck).model
        variations={k:[] for k in ('ordinary','mask_measured_fingers','mask_previous_jaw','mask_both')}
        for idx in valid.split(48):
            (front,wrist,q,prev,lang),target=bank.batch(idx);gold=target[:,0]
            ix=torch.arange(len(idx),device='cuda')
            for name,result in variations.items():
                measured=q.clone();prior=prev.clone()
                if name in ('mask_measured_fingers','mask_both'):measured[...,6:]=m.q_mean[6:]
                if name in ('mask_previous_jaw','mask_both'):prior[...,6]=m.a_mean[6]
                h=m.encode(front,wrist,measured,prior,lang)
                y=m.native(m.forecasts(h[:,bank.offsets+HISTORY-1]))
                stage=splits[None].expand(len(idx),-1)
                if m.mode=='fixed':cut=torch.full_like(ix,10)
                else:
                    l=m.logit(h,stage+HISTORY-1,stage,y[:,0])[:,:-1]
                    cut=torch.cat((l>0,torch.ones_like(l[:,:1],dtype=torch.bool)),1).int().argmax(1)+FIRST
                t=bank.horizon[None].expand(len(ix),-1)
                u=torch.where((t<cut[:,None])[...,None],y[:,0],y[ix,cut-FIRST+1][ix[:,None],(t-cut[:,None]).clamp_min(0)])
                mae=(u[...,:6]-gold[...,:6]).abs().mean((1,2));jaw=(u[...,6]==gold[...,6]).float().mean(1)
                result.append(torch.stack((cut,mae,jaw),-1).cpu().numpy())
        arrays={k:np.concatenate(v)for k,v in variations.items()};base=arrays['ordinary']
        task=bank.tasks[valid].cpu().numpy()
        rng=np.random.default_rng(19254);checks={}
        for key,a in arrays.items():
            difference=np.stack(((a[:,0]!=base[:,0]),a[:,1]-base[:,1],a[:,2]-base[:,2]),1)
            by=np.stack([difference[task==k].mean(0)for k in np.unique(task)])
            boot=by[rng.integers(len(by),size=(5000,len(by)))].mean(1)
            checks[key]={'macro_task':[float(v)for v in by.mean(0)],'task_bootstrap_interval':np.quantile(boot,[.025,.975],axis=0).tolist()}
        dest.parent.mkdir(exist_ok=True)
        write(dest,dict(weights=sha(ck),n=len(valid),tasks=len(np.unique(task)),columns=['fraction_boundaries_changed','arm_MAE_minus_ordinary','jaw_accuracy_minus_ordinary'],
            evaluation='Descriptive source-mean occlusion on reused validation histories. The frozen cameras still show the gripper, and the other robot/readout channels are preserved. Native action success was not remeasured.',conditions=checks))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
