"""Visual feedback controller. This module accepts camera/proprioception arrays only."""
from pathlib import Path
import numpy as np
import os
from motor_policy import MotorController
from direct_model import DirectMotor
from relative_motor import RelativeMotor

class Actor:
    def __init__(self,root,method,vision):
        if method=='direct':self.policy=DirectMotor(Path(root)/'direct.npz')
        elif method in ('relative','relative_stale'):self.policy=RelativeMotor(Path(root)/'relative.npz')
        else:self.policy=MotorController(Path(root)/'source'/('neural.npz' if method=='neural' else 'affine.npz'))
        self.method=method;self.vision=vision;self.memory=os.getenv('RECOVERY_TRACK_MEMORY','0')=='1'

    def locate(self,frames):
        self.vision.send(np.ascontiguousarray(frames,dtype='uint8').tobytes())
        xyz,conf=self.vision.recv()
        return np.median(np.asarray(xyz),axis=0),np.median(np.asarray(conf),axis=0)

    def start(self,prefix,q,prev,goal,retry):
        self.goal=goal;self.retry=retry;self.previous=prev.copy()
        xyz,conf=self.locate(prefix[:12:3]);self.target=xyz[goal,:2].copy();self.plate=xyz[2].copy()
        self.policy.reset(q,self.plate,self.target if retry else q[:2],int(retry))
        self.duration=self.policy.duration if self.method in ('direct','relative','relative_stale') else int(self.policy.w['cuts'+str(int(retry))][-1])
        self.observations=[[-1,*self.target,*self.plate,*conf]]
        self.target_history=[];self.plate_history=[]

    def step(self,frame,q,t):
        if self.method not in ('stale','relative_stale'):
            # Update the target while the camera can still see the released mug, before descent.
            target=self.retry and t in (33,37,41,45,49,53,57,61,65)
            # Observe the destination all the way into transport, including disturbances after planning.
            plate=t%12==0
            if target or plate:
                xyz,conf=self.locate(frame[None])
                if target and (not self.memory or np.linalg.norm(xyz[self.goal,:2]-self.target)<.15):
                    self.target_history.append(xyz[self.goal,:2]);self.target=np.median(self.target_history[-3:],axis=0)
                    self.policy.target=self.target.copy()
                # Retain the last visible destination when the arm covers it. Distance uses
                # measured proprioception and previous image estimates only.
                seen=not self.memory or (np.linalg.norm(q[:2]-self.plate[:2])>.11 and np.linalg.norm(xyz[2,:2]-self.plate[:2])<.18)
                if plate and seen:
                    self.plate_history.append(xyz[2]);self.plate=np.median(self.plate_history[-3:],axis=0)
                    self.policy.plate=self.plate.copy()
                self.observations.append([t,*self.target,*self.plate,*conf])
        a=self.policy.step(q,self.previous,t)
        self.previous=a.copy();return a
