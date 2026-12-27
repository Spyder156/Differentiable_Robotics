"""Learn a local visual response and update its control Jacobian from actually observed movements."""
from pathlib import Path
import json
import numpy as np
from control import Controller,Forward
from protocol import ACTIONS


PHI=np.c_[np.full(7,.25),ACTIONS[:,:3]/.18,(ACTIONS[:,-1]>0).astype('f')].astype('float32')


def nearby(z,starts,sd,k):
    if k==len(starts):return np.arange(k)
    distance=np.square((starts-z)*sd).mean(-1)
    return np.argsort(distance,kind='stable')[:k]


def correction(residual,action,strength,clip):
    v=PHI[action];norm=np.linalg.norm(residual)
    return strength*np.outer(v,residual*min(1.,clip/max(norm,1e-9)))/(.2+v@v)


class Adaptive(Controller):
    def __init__(self,root):
        super().__init__(root.parent)
        with np.load(root/'jacobian.npz') as f:
            self.starts=f['starts'];self.effects=f['effects'];self.rt=f['transform'];self.sd=f['sd'];self.k=int(f['k']);self.eta=float(f['eta']);self.clip=float(f['clip'])
        self.trace=[]

    def select(self,arm,current,goal,remaining,previous):
        if arm=='raw_direct':return super().select(arm,current,goal,remaining,previous)
        z=current['raw'];zg=goal['raw'];local=arm.startswith('local');strength=self.eta if arm in ('local_online','global_online') else .5 if arm=='local_online_half' else 0.
        if remaining==4:self.adjustment=np.zeros((5,7),np.float32);self.last=None
        norms=None
        if self.last is not None:
            old,pred,uncorrected=self.last;delta=(z-old)@self.rt;res=delta-pred
            norms=[float(np.linalg.norm(res)),float(np.linalg.norm(delta-uncorrected)),float(np.linalg.norm(delta))]
            self.adjustment+=correction(res,previous,strength,self.clip)
        k=self.k if local else len(self.starts);neighbors=nearby(z,self.starts,self.sd,k);base=self.effects[neighbors].mean(0)
        effects=base+(PHI@self.adjustment)[:,None,:];solver=Forward(np.zeros(0,'f'),effects,0.)
        seq=solver.plan((zg-z)@self.rt,remaining,previous).tolist();a=seq[0];phase=int(a==previous)
        self.trace.append(dict(arm=arm,remaining=remaining,chosen=a,measured_prediction_errors=norms,adjustment_norm=float(np.linalg.norm(self.adjustment))))
        self.last=(z.copy(),effects[a,phase].copy(),base[a,phase].copy());return seq
