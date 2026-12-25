"""Deploy a learned stopping rule with recurrent feedback and exactly two launches per 20 ticks."""
from copy import copy
import torch
from dense_model import BLOCK,FIRST,LAST,DenseModel
from multichunk import DestinationController


class DenseController:
    def __init__(self,router_checkpoint,motor_checkpoint,device='cuda',schedule=None,token='normal',mask_inertia=False):
        self.device=torch.device(device);ck=torch.load(router_checkpoint,map_location=device,weights_only=True);self.mode=ck['mode'];self.threshold=float(ck['threshold']);self.router=DenseModel().to(device).eval();self.router.load_state_dict(ck['net']);self.motor=DestinationController(motor_checkpoint,device=device,token=token);self.schedule=schedule;self.mask_inertia=mask_inertia;self.reset(0)

    def fork(self):
        other=copy(self);other.motor=self.motor.fork();other.reset(self.task);return other

    def reset(self,task_id,seed=None):
        self.task=int(task_id);self.t=0;self.previous_q=None;self.hidden=None;self.local=[];self.did_cut=False;self.motor.reset(task_id,seed=seed)

    @torch.inference_mode()
    def step(self,zt,proprio,previous_action,force_start=None,inertia=None):
        z=torch.as_tensor(zt,device=self.device,dtype=torch.float32).reshape(1,1,-1);q=torch.as_tensor(proprio,device=self.device,dtype=torch.float32).reshape(1,1,-1);p=torch.as_tensor(previous_action,device=self.device,dtype=torch.float32).reshape(1,1,-1)
        h,self.hidden=self.router.sequence(z,q,p,q if self.previous_q is None else self.previous_q,self.hidden);self.previous_q=q;self.local=(self.local+[h[0,0]])[-9:]
        score=float(self.router.scores(torch.stack(self.local)[None],'free' if self.mode=='free' else 'geometry')[0,-1]);phase=self.t%BLOCK;value=0.;cut=phase==0
        if phase==0:self.did_cut=False
        elif not self.did_cut:
            if self.mode=='fixed' or self.schedule=='fixed10':cut=phase==10
            elif phase==LAST:cut=True
            elif FIRST<=phase<LAST:value=float(self.router.decision(score,phase));cut=value>=self.threshold
        if force_start is not None:cut=bool(force_start)
        if cut and phase:self.did_cut=True
        action,info=self.motor.step(zt,proprio,previous_action,force_start=cut);self.t+=1;info.update(score=score,logit=value,threshold=self.threshold,phase=phase,router_mode=self.mode);return action,info
