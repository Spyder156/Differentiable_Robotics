"""Streaming variable-length destination tokenizer on the fixed-ten feedback controller."""
from copy import copy
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from anchor import D, components, next_move

MIN_AGE=5
MAX_AGE=18


def sensor_inputs(q,prev,old):
    scale=q.new_tensor([4,4,4,.32,.32,.32,24,24]);diff=q.new_tensor([50,50,50,5,5,5,100,100])
    return torch.cat((q*scale,((q-old)*diff).clamp(-8,8),prev),-1)


def turn(states):
    t=torch.arange(states.shape[1],device=states.device);values=[]
    for lag in (2,4):
        mid=states[:,(t-lag).clamp_min(0)];a=mid-states[:,(t-2*lag).clamp_min(0)];b=states-mid
        product=a.norm(dim=-1)*b.norm(dim=-1)
        values.append(((product-(a*b).sum(-1))/(2*product+1.e-5)).clamp(0,1))
    return torch.stack(values).mean(0)


class Mixer(nn.Module):
    def __init__(self,inertia_dim=0):
        super().__init__();self.inertia_dim=inertia_dim
        if inertia_dim:
            self.identity=nn.Linear(inertia_dim,80,bias=False);self.selector=nn.Linear(D,80)
            self.register_buffer('imu_mean',torch.zeros(inertia_dim));self.register_buffer('imu_std',torch.ones(inertia_dim))
        self.visual=nn.Linear(D,80);self.robot=nn.Linear(23,80);self.recurrent=nn.GRU(80,80,batch_first=True)
        self.enrich=nn.Sequential(nn.LayerNorm(80),nn.Linear(80,48),nn.Tanh());self.plan=nn.Sequential(nn.Linear(48+D,96),nn.GELU(),nn.Linear(96,D))
        nn.init.zeros_(self.plan[-1].weight);nn.init.zeros_(self.plan[-1].bias)

    def sequence(self,z,q,prev,old=None,hidden=None,inertia=None,mask_inertia=False):
        old=torch.cat([q[:,:1],q[:,:-1]],1) if old is None else old
        x=self.visual(z)+self.robot(sensor_inputs(q,prev,old))
        if self.inertia_dim and not mask_inertia:
            if inertia is None:raise ValueError('INERTIA-fusion model needs frame-synchronous encoder_v1c features')
            observed=((inertia.float()-self.imu_mean)/self.imu_std).clamp(-8,8)
            x=x+self.selector(z).sigmoid()*self.identity(observed)
        x,hidden=self.recurrent(x.tanh(),hidden)
        return self.enrich(x),hidden

    def destination_move(self,base,context):
        return base+.65*self.plan(torch.cat([base,context],-1)).tanh()

    def scores(self,h,mode):
        return h[...,0].mul(4).sigmoid() if mode=='free' else turn(h)


def logits(score,age):
    return .48*(age-10)+8*(score-.5)


@lru_cache(maxsize=3)
def deployed_anchor(device):return components(device)


class DestinationController:
    def __init__(self,checkpoint,device='cuda',schedule=None,token='normal',mask_inertia=False):
        self.device=torch.device(device);self.pol,self.dec=deployed_anchor(str(self.device))
        ck=torch.load(Path(checkpoint),map_location=self.device,weights_only=True);self.model=Mixer(ck.get('inertia_dim',0)).to(self.device).eval();self.model.load_state_dict(ck['model']);self.mask_inertia=mask_inertia
        self.mode=ck['mode'];self.threshold=float(ck['threshold']);self.schedule=schedule or 'native';self.token_mode=token
        if self.schedule not in ('native','fixed10','phase_random','quota40'):raise ValueError(self.schedule)
        if token not in ('normal','zero','previous'):raise ValueError(token)
        self.reset(0)

    def fork(self):
        other=copy(self);other.reset(self.task);return other

    def reset(self,task_id,seed=None):
        self.task=int(task_id);self.t=0;self.last=-1;self.chunks=0;self.memory=[];self.frames=[];self.local=[];self.hidden=None;self.previous_q=None;self.move=None;self.scene=None
        self.rng=np.random.default_rng(self.task+1927 if seed is None else seed);self.random_length=10

    @torch.inference_mode()
    def step(self,zt,proprio,previous_action,force_start=None,inertia=None):
        z=torch.as_tensor(zt,device=self.device,dtype=torch.float32).reshape(D);q=torch.as_tensor(proprio,device=self.device,dtype=torch.float32).reshape(8)
        p=torch.as_tensor(previous_action,device=self.device,dtype=torch.float32).reshape(7);old=q if self.previous_q is None else self.previous_q
        if inertia is not None:inertia=torch.as_tensor(inertia,device=self.device,dtype=torch.float32).reshape(1,1,-1)
        h,self.hidden=self.model.sequence(z[None,None],q[None,None],p[None,None],old[None,None],self.hidden,inertia,self.mask_inertia);self.previous_q=q
        self.local=(self.local+[h[0,0]])[-9:];score=float(self.model.scores(torch.stack(self.local)[None],self.mode)[0,-1]);age=self.t-self.last
        value=float(logits(score,age));cut=age>=MAX_AGE or (age>=MIN_AGE and value>=self.threshold)
        if self.mode=='fixed' or self.schedule=='fixed10':cut=age>=10
        if self.schedule=='phase_random':cut=age>=self.random_length
        if self.schedule=='quota40':
            phase=self.t%40;remaining=4-self.chunks
            if phase==0:cut=True;self.chunks=0
            else:cut=remaining>0 and age>=MIN_AGE and phase>=40-MAX_AGE*remaining and (cut or phase>=40-MIN_AGE*remaining)
        if force_start is not None:cut=bool(force_start)
        cut=cut or self.t==0
        if cut:
            if self.move is not None:self.memory.append(torch.cat([self.frames[0],self.move]))
            self.scene=z if self.scene is None else self.scene;base=next_move(self.pol,self.scene,self.memory)
            self.move=self.model.destination_move(base,h[0,0]);self.frames=[];self.last=self.t;self.chunks+=1;self.random_length=int(self.rng.integers(5,16))
        self.frames.append(z);first=self.frames[0];move=self.move
        if self.token_mode=='zero':move=torch.zeros_like(move)
        if self.token_mode=='previous' and self.memory:move=self.memory[-1][D:]
        destination=first+move;obs=torch.stack(self.frames)[None];pad=torch.zeros(obs.shape[:2],device=z.device,dtype=torch.bool)
        action=self.dec(obs,destination[None],first[None],pad)[0,-1];self.t+=1
        return action,dict(start=bool(cut),age=self.t-self.last-1,score=score,logit=value,threshold=self.threshold,destination=destination,move=move)
