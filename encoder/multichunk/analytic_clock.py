"""An explicit previous-gripper-command refresh rule under the registered 40-tick quota."""
import numpy as np
from multichunk import MIN_AGE,MAX_AGE


class GripperClock:
    """Tick accepts the gripper command already executed before the observation."""
    def __init__(self,batch=1):
        self.t=0;self.previous=np.zeros(batch,bool);self.pending=np.zeros(batch,bool)
        self.last=np.zeros(batch,int);self.count=np.zeros(batch,int)

    def tick(self,previous_gripper_command):
        sign=np.asarray(previous_gripper_command).reshape(self.previous.shape)>0
        if self.t>=2:self.pending|=sign!=self.previous
        phase=self.t%40;age=self.t-self.last;remaining=4-self.count
        if phase==0:
            cut=np.ones_like(sign);self.count[:]=0
        else:
            desired=self.pending|(age>=10)
            cut=(remaining>0)&(age>=MIN_AGE)&(phase>=40-MAX_AGE*remaining)&(desired|(age>=MAX_AGE)|(phase>=40-MIN_AGE*remaining))
        self.last[cut]=self.t;self.count+=cut;self.pending[cut]=False;self.previous=sign;self.t+=1
        return cut


def from_actions(actions):
    """Rows are demonstrations. The decision at t reads action t−1 only."""
    batch,T=actions.shape;rule=GripperClock(batch);cuts=[]
    for t in range(T):cuts.append(rule.tick(np.zeros(batch) if t==0 else actions[:,t-1]))
    return np.stack(cuts,axis=1)
