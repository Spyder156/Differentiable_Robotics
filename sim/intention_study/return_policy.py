"""A stochastic intention issuer with a strictly immutable downstream feedback motor."""
import copy
from collections import deque

import numpy as np
import torch
from torch import nn

from model import D, IntentMotor, Policy


class Issuer(nn.Module):
    """Exact existing causal mixer and opening mapping; no outcome-specific input or layer."""
    def __init__(self,motor):
        super().__init__()
        self.motion=copy.deepcopy(motor.motion)
        self.issue=copy.deepcopy(motor.issue)

    def forward(self,h):
        z=IntentMotor.mix(self,h)[...,-1,:]
        return IntentMotor.issue_token(self,z)


class ReturnPolicy(Policy):
    def __init__(self, model, issuer=None, device='cuda', sigma=0., noise_seed=0):
        self.issuer=(issuer if issuer is not None else Issuer(model)).to(device)
        self.sigma=float(sigma)
        self.rng=torch.Generator(device='cpu').manual_seed(int(noise_seed))
        super().__init__(model,device=device,schedule='fixed')

    @classmethod
    def load(cls,path,device='cuda',**unused):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['format']=='return-issuer-1'
        motor=IntentMotor('intention');motor.load_state_dict(ck['state']);motor.requires_grad_(False)
        issuer=Issuer(motor);issuer.load_state_dict(ck['issuer']);issuer.requires_grad_(False)
        return cls(motor.to(device).eval(),issuer.to(device).eval(),device)

    def reset(self):
        super().reset()
        self.source_history=deque(maxlen=5)
        self.open_record=None

    @torch.inference_mode()
    def step_base(self,h,tick,force_start=None,active_override=None):
        tick=int(tick)
        assert tick==self.last_tick+1
        self.last_tick=tick
        self.source_history.append(h)
        hist=[self.source_history[0]]*(5-len(self.source_history))+list(self.source_history)
        history=torch.stack(hist)[None]
        observed=self.model.mix(history)[0,-1]
        launch=tick%10==0
        if force_start is not None:
            assert bool(force_start)==launch, "Physical return fits use a fixed ten-control period"
        assert active_override is None
        self.open_record=None
        if launch:
            mean=self.issuer(history)[0]
            if self.sigma:
                eps=torch.randn(D,generator=self.rng,device='cpu').to(mean.device)
                self.token=mean+self.sigma*eps
            else:self.token=mean
            self.proposal=self.model.proposal_from_token(self.token)
            self.launch_tick=tick
            self.open_record=(history[0].cpu().numpy().copy(),mean.cpu().numpy().copy(),self.token.cpu().numpy().copy())
        age=tick-self.launch_tick
        y=self.model.execute(self.token,observed,age,self.proposal)
        a=self.model.native(y).cpu().numpy()
        return a,dict(start=launch,age=age,phase=tick%20,score=None,token=self.token.cpu().numpy().copy(),
            plan=self.model.native(self.proposal).cpu().numpy(),observed=observed.cpu().numpy(),normalized_action=y.cpu().numpy())


def export_checkpoint(path,motor,issuer,metadata):
    state={k:v.detach().cpu() for k,v in motor.state_dict().items()}
    issue={k:v.detach().cpu() for k,v in issuer.state_dict().items()}
    tmp=path.with_suffix('.part')
    torch.save(dict(format='return-issuer-1',kind='intention',state=state,issuer=issue,metadata=metadata),tmp)
    tmp.replace(path)
