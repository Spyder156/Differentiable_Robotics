"""Independent all-seven-command behavior policy with a learned elapsed-time embedding."""
import numpy as np
def features(q,decision,target,plate):
    q=np.asarray(q);decision=np.asarray(decision)
    return np.concatenate([q[...,3:],q[...,:3]-decision[...,:3],target-q[...,:2],plate-q[...,:3],
                           decision[...,:3],target-decision[...,:2],plate-decision[...,:3]],axis=-1)
class DirectMotor:
    def __init__(self,weights):
        with np.load(weights) as f:self.w={k:f[k] for k in f.files}
    def reset(self,q,plate,target,retry):
        self.decision=np.array(q);self.plate=np.array(plate);self.target=np.array(target);self.branch=int(retry)
        self.duration=int(self.w['lengths'][self.branch])
    def step(self,q,prev,t):
        v=features(q,self.decision,self.target,self.plate)
        x=np.r_[np.clip((v-self.w['mean'])/self.w['std'],-12,12),self.w['embed'][self.branch,t]]
        for i in range(3):
            x=x@self.w['w'+str(i)]+self.w['b'+str(i)]
            if i<2:x=np.maximum(x,0)
        return np.clip(x,-1,1).astype('f')
