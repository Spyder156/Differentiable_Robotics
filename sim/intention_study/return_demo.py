"""Use only real, aligned expert action windows and their frozen observed feature histories."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from return_protocol import SOURCE_TASK_IDS


class DemoBank:
    def __init__(self,root):
        ids=set(x for rows in SOURCE_TASK_IDS.values() for x in rows)
        self.rows=[]
        registry=json.loads((root/'inputs/design.json').read_text())['splits']['train']
        self.file_ids=[]
        for r in registry:
            if r['task'] not in ids:continue
            p=root/'features'/f"ep{r['id']}.npz"
            with np.load(p,allow_pickle=False) as z:
                assert int(z['task'])==r['task'] and int(z['episode'])==r['id']
                h=z['h'].astype('f');a=z['a'].astype('f')
            if len(a)>=10:
                self.file_ids.append(r['id']);self.rows.append((h,a))
        assert len(self.rows)>=len(ids)

    def sample(self,rng,count,device):
        windows=[];targets=[];ids=[];ticks=[]
        for _ in range(count):
            ep=int(rng.integers(len(self.rows)));h,a=self.rows[ep]
            t=int(rng.integers(len(a)-9))
            windows.append(h[np.maximum(np.arange(t-4,t+10),0)])
            targets.append(a[t:t+10]);ids.append(self.file_ids[ep]);ticks.append(t)
        x=torch.from_numpy(np.stack(windows)).to(device);y=torch.from_numpy(np.stack(targets)).to(device)
        return x,y,ids,ticks


def decode(motor,token,episode_h):
    observed=motor.mix(episode_h)[:,4:]
    plan=motor.proposal_from_token(token)
    ages=torch.arange(10,device=token.device)[None]
    return motor.execute(token[:,None],observed,ages,plan[:,None])


@torch.inference_mode()
def choose_sigma(motor,issuer,bank,device):
    h,_,ids,ticks=bank.sample(np.random.default_rng(826341),256,device)
    mu=issuer(h[:,:5])
    scale=float(mu.std(dim=0,unbiased=False).square().mean().sqrt().clamp_min(.01))
    base=motor.native(decode(motor,mu,h))
    generator=torch.Generator(device='cpu').manual_seed(182)
    eps=torch.randn(4,*mu.shape,generator=generator).to(device)
    candidates=[]
    for coef in (.05,.1,.2,.35,.5,.8):
        sigma=coef*scale
        actions=torch.stack([motor.native(decode(motor,mu+sigma*e,h)) for e in eps])
        rms=float((actions[...,:6]-base[None,...,:6]).square().mean().sqrt())
        jaw=float((actions[...,6]!=base[None,...,6]).float().mean())
        candidates.append(dict(coefficient=coef,sigma=sigma,arm_rms=rms,jaw_flip=jaw))
    eligible=[r for r in candidates if r['jaw_flip']<=.05]
    best=min(eligible,key=lambda r:(abs(r['arm_rms']-.04),r['sigma'])) if eligible else min(candidates,key=lambda r:(r['jaw_flip'],abs(r['arm_rms']-.04)))
    return dict(selected=best,candidates=candidates,window_ids=ids,window_ticks=ticks,scale=scale)


def imitation_loss(motor,issuer,h,actions):
    token=issuer(h[:,:5])
    command=decode(motor,token,h)
    standardized=((actions[...,:6]-motor.parent.a_mean[:6])/motor.parent.a_sd[:6]).clamp(-10,10)
    arm=F.smooth_l1_loss(command[...,:6],standardized)
    jaw=F.binary_cross_entropy_with_logits(command[...,6],(actions[...,6]>0).float())
    return arm+jaw
