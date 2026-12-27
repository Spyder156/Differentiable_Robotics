"""Frozen camera-only transition and inverse controllers under equal native calibration budgets."""
from itertools import product
from pathlib import Path
import numpy as np

EYE=np.eye(7,dtype=np.float32)
PREV=np.vstack([EYE,np.zeros((1,7),'f')])
PAIRS=np.eye(49,dtype=np.float32)


def transition_features(z, velocity, previous, current):
    z=np.atleast_2d(z);n=len(z)
    previous=np.broadcast_to(previous,(n,)).astype(int);current=np.broadcast_to(current,(n,)).astype(int)
    q=np.broadcast_to(velocity,z.shape);known=previous>=0
    repeat=(previous==current).astype('f')[:,None]
    pairs=PAIRS[np.maximum(0,previous)*7+current]*known[:,None]
    return np.column_stack([np.ones(n,'f'),EYE[current],PREV[previous],repeat,pairs,z,q,q*(current==1)[:,None],z*(current==1)[:,None]]).astype('f')


def direct_features(z,delta,velocity,previous,steps):
    z=np.atleast_2d(z);n=len(z)
    prev=np.broadcast_to(previous,(n,)).astype(int);delta=np.broadcast_to(delta,z.shape);vel=np.broadcast_to(velocity,z.shape)
    norm=np.linalg.norm(delta,axis=1,keepdims=True);u=delta/np.maximum(norm,.05)
    horizon=np.broadcast_to(np.minimum(steps,2),(n,))[:,None]-1
    return np.column_stack([np.ones(n,'f'),z,vel,PREV[prev],delta,u,u*horizon,z*u,vel*u,delta*horizon]).astype('f')


class MixedController:
    def __init__(self,root):
        with np.load(Path(root)/'weights.npz') as f:self.w={k:f[k]for k in f.files}
        self.sequences={n:np.array(list(product(range(7),repeat=n)),dtype=np.int8)for n in range(1,5)}
        self.last=None

    def select(self,arm,current,goal,remaining,previous):
        w=self.w;mode=arm.split('_')[0];z=(current['raw']@w['frame']-w['center'])/w['scale']
        g=(goal['raw']@w['frame']-w['center'])/w['scale']
        v=np.zeros_like(z) if remaining==4 else z-self.last
        self.last=z.copy()
        if arm.endswith('_direct'):
            x=direct_features(z[None],g-z,v,previous,remaining)
            return [int((x@w[mode+'_direct']).argmax())]
        seq=self.sequences[remaining];n=len(seq);at=np.broadcast_to(z,(n,len(z)));last=np.broadcast_to(v,at.shape);prev=previous
        for t in range(remaining):
            action=seq[:,t];x=transition_features(at,last,prev,action)
            last=w[mode+'_baseline'][action]+x@w[mode+'_world']
            at=at+last;prev=action
        return seq[int(np.square(at-g).sum(1).argmin())].tolist()
