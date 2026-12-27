"""Measure rank of the actual signed clock trajectory and isolate its context from its phase prior."""
from pathlib import Path
import json
import numpy as np
import torch
from clock import Clock,decisions
from train_actor import ROOT,atomic


def spectrum(samples):
    flat=samples.reshape(-1,samples.shape[-1]).float();flat=flat-flat.mean(0)
    eig=torch.linalg.eigvalsh(flat.T@flat/len(flat)).clamp_min(0).flip(0);p=eig/eig.sum().clamp_min(1e-12)
    return dict(effective_rank=float((-(p*p.clamp_min(1e-12).log()).sum()).exp()),top3_fraction=float(p[:3].sum()),width=len(eig))


@torch.inference_mode()
def run():
    root=ROOT;out=root/'clock_geometry';out.mkdir(exist_ok=True)
    for rep in ('dino','predictive','straight'):
        for seed in (11,22,33):
            tag=f'{rep}_{seed}';target=out/(tag+'.json')
            if target.exists():continue
            ck=torch.load(root/'routers'/(tag+'_signed.pt'),weights_only=True)
            clock=Clock('signed').cuda().eval();clock.load_state_dict(ck['weights']);th=ck['threshold']
            calibrated=None;report={}
            for split in ('validation','unseen'):
                tab=torch.load(root/'table'/f'{tag}_{split}.pt',weights_only=True)
                starts=tab['starts'][::5].cuda();cost=tab['cost'][::5].cuda();obs=tab['obs'].cuda()
                xyz=[];logits=[];t=torch.arange(20,device='cuda')
                for ix in starts.split(160):
                    x=obs[ix[:,None]+t].float();h,_=clock.memory(clock.stem(x));xyz.append(clock.trajectory(h));logits.append(clock(x))
                v=torch.cat(xyz);s=torch.cat(logits);delta=v[:,1:]-v[:,:-1]
                tang=torch.nn.functional.normalize(delta,dim=-1);angles=torch.rad2deg(torch.acos((tang[:,1:]*tang[:,:-1]).sum(-1).clamp(-1,1)))
                if calibrated is None:calibrated=s.mean(0)
                real=decisions(s,th);phase_only=decisions(calibrated[None],th).expand_as(real);ids=torch.arange(len(real),device='cuda')
                variance=s[:,6:14].var(0,unbiased=False).mean()/s[:,6:14].var(unbiased=False).clamp_min(1e-10)
                report[split]=dict(blocks=len(real),positions=spectrum(v),phase_centered_positions=spectrum(v-v.mean(0)),
                    step_vectors=spectrum(delta),median_turn_degrees=float(angles.median()),within_phase_logit_variance_fraction=float(variance),
                    phase_only_second=int(phase_only[0])+6,learned_error=float(cost[ids,real].mean()),
                    phase_only_error=float(cost[ids,phase_only].mean()),fixed10_error=float(cost[:,4].mean()),
                    fraction_different_from_phase_constant=float((real!=phase_only).float().mean()))
            atomic(target,dict(rep=rep,seed=seed,threshold=th,trajectory_width=48,results=report))


if __name__=='__main__':run()
