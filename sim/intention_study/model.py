"""A persistent instruction token and command queue with one shared causal observer."""
from collections import deque
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
try:
    from pixel_actor import PixelActor,resize_rgb
except ImportError:
    from sim.fair_motion_models.model import PixelActor,resize_rgb

D=96
HORIZON=20
FIRST,LAST=5,15

class IntentMotor(nn.Module):
    def __init__(self,kind='intention'):
        super().__init__()
        if kind not in ('intention','command'):raise ValueError(kind)
        self.kind=kind
        self.parent=PixelActor('fixed')
        self.parent.requires_grad_(False)
        self.parent.motor.requires_grad_(True)
        self.motion=nn.Sequential(nn.LayerNorm(3*D),nn.Linear(3*D,128),nn.GELU(),nn.Linear(128,D))
        self.issue=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,128),nn.SiLU(),nn.Linear(128,D))
        for block in (self.motion,self.issue):
            nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
        self.token_feedback=nn.Linear(D,64)
        self.observed_feedback=nn.Linear(D,64,bias=False)
        self.phase=nn.Embedding(HORIZON,64)
        self.feedback_read=nn.Linear(64,7)
        nn.init.zeros_(self.feedback_read.weight);nn.init.zeros_(self.feedback_read.bias)
        self.plan_view=nn.Linear(D,D)
        self.path=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        self.reference=nn.Linear(2*D,D)
        self.offset=nn.Parameter(torch.tensor(-1.6))
        self.register_buffer('threshold',torch.zeros(()))

    @classmethod
    def from_parent(cls,path,kind='intention'):
        model=cls(kind)
        model.parent.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state'])
        return model

    @classmethod
    def load(cls,path,device='cuda',kind=None):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        model=cls(kind or ck.get('kind','intention'));model.load_state_dict(ck['state'])
        return model.to(device).eval()

    def encode(self,front,wrist,q,previous,language):
        return self.mix(self.parent.encode(front,wrist,q,previous,language))

    def mix(self,h):
        # All three coordinates were observed by this tick. No look-ahead or velocities from future frames.
        t=torch.arange(h.shape[-2],device=h.device)
        d1=h-h[..., (t-2).clamp_min(0),:]
        d2=h[..., (t-2).clamp_min(0),:]-h[..., (t-4).clamp_min(0),:]
        return h+self.motion(torch.cat((h,d1,d2),-1))

    def issue_token(self,h):
        return h+self.issue(h)

    def correction(self,token,observed,age):
        position=self.phase(age.long().clamp(0,HORIZON-1))
        return self.feedback_read(F.silu(self.token_feedback(token)+self.observed_feedback(observed)+position))

    def proposal_from_token(self,token):
        raw=self.parent.forecasts(token)
        ages=torch.arange(HORIZON,device=token.device)
        return raw+self.correction(token.unsqueeze(-2),token.unsqueeze(-2),ages)

    def open(self,h):
        token=self.issue_token(h)
        return token,self.proposal_from_token(token)

    def execute(self,token,hnow,age,proposal,kind=None):
        age=torch.as_tensor(age,dtype=torch.long,device=token.device)
        shape=torch.broadcast_shapes(token.shape[:-1],hnow.shape[:-1],age.shape)
        idx=age.expand(shape).clamp(0,HORIZON-1)
        queued=proposal.expand(*shape,HORIZON,7).gather(-2,idx[...,None,None].expand(*shape,1,7)).squeeze(-2)
        if (kind or self.kind)=='command':return queued
        return queued+self.correction(token,hnow,idx)-self.correction(token,token,idx)

    def energy(self,triple,held):
        # Use the direction of a turn in all 96 dimensions in the context of the active intention.
        context=self.plan_view(held)
        s=triple+self.path(triple+context.unsqueeze(-2))
        incoming=F.normalize(s[...,1,:]-s[...,0,:],dim=-1,eps=1e-5)
        outgoing=F.normalize(s[...,2,:]-s[...,1,:],dim=-1,eps=1e-5)
        orient=F.normalize(self.reference(torch.cat((s[...,1,:],held),-1)),dim=-1,eps=1e-5)
        return math.sqrt(D)*(orient*(outgoing-incoming)).sum(-1)+self.offset

    def native(self,y):
        return self.parent.native(y)

class Policy:
    def __init__(self,model,device='cuda',schedule='fixed'):
        self.model=model.eval();self.device=torch.device(device);self.schedule=schedule;self.clock_teacher=None
        self.reset()

    @classmethod
    def load(cls,path,device='cuda',kind=None,schedule='fixed'):
        if kind is None and Path(path).name.startswith('command_'):kind='command'
        return cls(IntentMotor.load(path,device,kind),device,schedule)

    def set_clock_teacher(self,path):
        """Reuse a source-trained timing surface on this actor's actual history."""
        if self.last_tick>=0:raise ValueError('Attach the teacher before the first tick')
        self.clock_teacher=IntentMotor.load(path,self.device)
        return self

    def reset(self):
        self.clock_obs=deque(maxlen=5);self.clock_token=None
        self.frames=deque(maxlen=12);self.base=deque(maxlen=12);self.observed=deque(maxlen=5)
        self.token=None;self.proposal=None;self.launch_tick=None;self.last_tick=-1;self.second=False

    @torch.inference_mode()
    def step(self,front_rgb,wrist_rgb,q,previous,language,tick,force_start=None,active_override=None):
        tensors=[torch.as_tensor(resize_rgb(x),device=self.device)[None] for x in (front_rgb,wrist_rgb)]
        f,w=self.model.parent.frame_tokens(*tensors)
        return self.step_tokens(f[0],w[0],q,previous,language,tick,force_start,active_override)

    @torch.inference_mode()
    def step_tokens(self,f,w,q,previous,language,tick,force_start=None,active_override=None):
        to=lambda a:torch.as_tensor(a,device=self.device).float()
        self.frames.append(tuple(to(x) for x in (f,w,q,previous)))
        hist=[self.frames[0]]*(12-len(self.frames))+list(self.frames)
        h=self.model.parent.encode_tokens(*(torch.stack(x)[None] for x in zip(*hist)),to(language).reshape(1,-1))[0,-1]
        return self.step_base(h,tick,force_start,active_override)

    def execution_state(self,observed):
        return observed

    @torch.inference_mode()
    def step_base(self,h,tick,force_start=None,active_override=None):
        t=int(tick)
        if t!=self.last_tick+1:raise ValueError((t,self.last_tick))
        self.last_tick=t;phase=t%HORIZON
        self.base.append(h)
        z=self.model.mix(torch.stack(list(self.base))[None])[0,-1]
        self.observed.append(z)
        gate=self.clock_teacher if self.clock_teacher is not None else self.model
        clock_z=gate.mix(torch.stack(list(self.base))[None])[0,-1] if self.clock_teacher is not None else z
        self.clock_obs.append(clock_z)
        if phase==0:self.second=False
        eligible=not self.second and FIRST<=phase<=LAST
        score=None
        if eligible:
            obs=list(self.clock_obs)
            triple=torch.stack([obs[max(0,len(obs)-k-1)] for k in (4,2,0)])
            score=float(gate.energy(triple,self.clock_token if self.clock_teacher is not None else self.token))
        if self.schedule not in ('fixed','geometry'):raise ValueError(self.schedule)
        launch=phase==0 or (eligible and (phase==10 if self.schedule=='fixed' else phase==LAST or score>float(gate.threshold)))
        if force_start is not None:launch=bool(force_start)
        if launch:
            self.token,self.proposal=self.model.open(z)
            self.opening_observed=z
            if self.clock_teacher is not None:self.clock_token=gate.issue_token(clock_z)
            self.launch_tick=t
            if phase:self.second=True
        if self.token is None:raise ValueError('Missing initial token')
        age=t-self.launch_tick
        if not 0<=age<HORIZON:raise ValueError(('Plan exhausted',age))
        if active_override is not None:
            self.token=torch.as_tensor(active_override,device=self.device).float().reshape(D)
            self.proposal=self.model.proposal_from_token(self.token)
        y=self.model.execute(self.token,self.execution_state(z),age,self.proposal)
        native=self.model.native(y)
        return native.cpu().numpy(),dict(start=launch,age=age,phase=phase,score=score,token=self.token.cpu().numpy().copy(),
              plan=self.model.native(self.proposal).cpu().numpy(),observed=z.cpu().numpy(),normalized_action=y.cpu().numpy())
