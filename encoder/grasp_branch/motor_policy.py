"""NumPy deployment for a behavior-cloned, switched neural feedback policy."""
from pathlib import Path
import numpy as np


def goal_features(decision,plate,target,start):
    # Anchor the task in the gripper's decision frame for translation equivariance.
    return np.r_[1.,target-decision[:2],plate[:2]-decision[:2],plate[2]-decision[2],start-decision[:3],decision[2]]


def residual_features(q,previous,cmd,reference,start,tick,duration):
    return np.r_[np.clip((reference-q[:3])*8.,-3,3),cmd,q[:3]-start,q[3:],previous,tick/max(duration-1,1)]


class MotorController:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:self.w={k:z[k].copy() for k in z.files}

    def reset(self,decision_q,plate,target_xy,replan):
        self.decision=np.asarray(decision_q,dtype=float);self.plate=np.asarray(plate,dtype=float);self.target=np.asarray(target_xy,dtype=float)
        self.branch=int(replan);self.phase=-1;self.start=self.decision[:3].copy()

    def step(self,q,prev,tick):
        q=np.asarray(q,dtype=float);tick=int(tick);ends=self.w[f'cuts{self.branch}']
        phase=min(int(np.searchsorted(ends,tick,side='right')),len(ends)-1)
        start_tick=0 if phase==0 else int(ends[phase-1])
        if phase!=self.phase:self.start=q[:3].copy();self.phase=phase
        key=f'{self.branch}_{phase}'
        context=goal_features(self.decision,self.plate,self.target,self.start)
        reference=self.decision[:3]+context@self.w['goal'+key]
        translation=np.clip(self.w['gain']*(reference-q[:3]),-1,1)
        cmd=np.r_[translation,self.w['other'+key]]
        features=residual_features(q,np.asarray(prev),cmd,reference,self.start,tick-start_tick,int(ends[phase])-start_tick)
        x=np.r_[features,self.w['embedding'+key]]
        x=np.clip((x-self.w['mean'])/self.w['std'],-5,5)
        hidden=np.tanh(x@self.w['layer1']+self.w['bias1'])
        correction=.1*np.tanh(hidden@self.w['layer2']+self.w['bias2'])
        return np.clip(cmd+self.w['residual_scale']*correction,-1,1).astype('float32')


def make_controller(checkpoint):
    return MotorController(Path(checkpoint))
