"""Observation-only visual boundary router; the pretrained motor is fully separate."""
from copy import copy
from pathlib import Path
import torch
from torch import nn
from dense_model import BLOCK,FIRST,LAST,DenseModel
from multichunk import DestinationController,sensor_inputs


class BoundaryRouter(DenseModel):
    def __init__(self):
        super().__init__()
        self.visual=nn.Linear(192,80)
        self.goal=nn.Linear(512,80)
        del self.plan  # No motor parameters enter this timing-only model.

    def trajectory(self,vision,goal,q,previous,old=None,hidden=None,mask=False):
        if old is None:old=torch.cat((q[:,:1],q[:,:-1]),dim=1)
        inputs=self.robot(sensor_inputs(q,previous,old))+self.goal(goal)[:,None]
        x=torch.zeros_like(vision) if mask else vision
        encoded,hidden=self.recurrent((inputs+self.visual(x)).tanh(),hidden)
        return self.enrich(encoded),hidden


class RawProjection:
    def __init__(self,checkpoint,device='cuda'):
        ck=torch.load(checkpoint,weights_only=True,map_location=device);self.basis=ck['matrix'];self.bias=ck['bias'];self.name=ck['name']

    def __call__(self,raw):
        x=torch.as_tensor(raw,device=self.basis.device,dtype=self.basis.dtype)
        if x.shape[-1]!=13056:raise ValueError('Raw DINO input must be the unsmoothed CLS and 4x4 grid')
        return x@self.basis+self.bias


class MetricController:
    def __init__(self,router_checkpoint,motor_checkpoint,projection_checkpoint,device='cuda',schedule=None,token='normal',mask_inertia=False):
        self.device=torch.device(device);ck=torch.load(router_checkpoint,weights_only=True,map_location=device);self.router=BoundaryRouter().to(device).eval();self.router.load_state_dict(ck['net']);self.mode=ck['mode'];self.threshold=float(ck['threshold']);self.language=ck['language'];self.projection=RawProjection(projection_checkpoint,device);self.motor=DestinationController(motor_checkpoint,device=device,token=token);self.mask=mask_inertia;self.schedule=schedule
        if self.projection.name!=ck['source']:raise ValueError('The requested metric does not match this trained router')
        self.reset(0)

    def reset(self,task_id,seed=None):
        self.task=int(task_id);self.t=0;self.previous_q=None;self.hidden=None;self.local=[];self.triggered=False;self.motor.reset(task_id,seed=seed)

    def fork(self):
        other=copy(self);other.motor=self.motor.fork();other.reset(self.task);return other

    @torch.inference_mode()
    def step(self,zt,proprio,previous_action,raw_dino=None,force_start=None,inertia=None):
        if raw_dino is None:raise ValueError('Supply the current unsmoothed external-camera DINO features')
        v=self.projection(raw_dino).reshape(1,1,192);q=torch.as_tensor(proprio,device=self.device,dtype=v.dtype).reshape(1,1,8);a=torch.as_tensor(previous_action,device=self.device,dtype=v.dtype).reshape(1,1,7);old=q if self.previous_q is None else self.previous_q
        h,self.hidden=self.router.trajectory(v,self.language[self.task:self.task+1],q,a,old,self.hidden,self.mask);self.previous_q=q;self.local=(self.local+[h[0,0]])[-9:];score=float(self.router.scores(torch.stack(self.local)[None],self.mode)[0,-1]);phase=self.t%BLOCK;cut=False;value=0.
        if phase==0:self.triggered=False;cut=True
        elif not self.triggered:
            if self.schedule=='fixed10':cut=phase==10
            elif phase==LAST:cut=True
            elif FIRST<=phase<LAST:value=float(self.router.decision(score,phase));cut=value>=self.threshold
        if force_start is not None:cut=bool(force_start)
        if cut and phase:self.triggered=True
        act,info=self.motor.step(zt,proprio,previous_action,force_start=cut);self.t+=1;info.update(start=bool(cut),score=score,logit=value,threshold=self.threshold,phase=phase);return act,info
