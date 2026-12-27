"""Four-command source-only forward planner and independently fitted image inverse controller."""
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-8)


class Forward:
    def __init__(self, transform, effects, penalty):
        self.transform=transform if transform.size else None
        self.effects=effects
        self.penalty=float(penalty)
        self.cache={}

    def plan(self, delta, remaining, previous=-1):
        delta=delta if self.transform is None else delta@self.transform
        key=(remaining,previous)
        if key not in self.cache:
            seq=np.asarray(list(product(range(7),repeat=remaining)),np.int8)
            before=np.c_[np.full(len(seq),previous,dtype=int),seq[:,:-1]]
            predicted=np.cumsum(self.effects[seq,(seq==before).astype(int)],axis=1)
            weights=np.full(remaining,self.penalty/max(1,remaining-1));weights[-1]=1.
            self.cache[key]=(seq,np.einsum('t,ntd->nd',weights,predicted).astype('f'),
                             np.einsum('t,ntd,ntd->n',weights,predicted,predicted).astype('f'))
        seq,means,sq=self.cache[key]
        return seq[np.argmin(sq-2*(means@delta))].copy()


class InverseNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.read=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.12),nn.Linear(128,7))

    def forward(self,x):return self.read(x)


def inverse_vectors(start,delta,remaining,stats):
    """Only the current/goal image, plus the remaining action budget, enter the inverse model."""
    mu,inv_std,delta_std=stats
    u=delta*delta_std
    scale=np.linalg.norm(u,axis=-1,keepdims=True)
    return np.concatenate([8*unit(u), .12*np.clip((start-mu)*inv_std,-5,5),
                           np.log1p(scale)/np.maximum(1,np.asarray(remaining).reshape(-1,1))],axis=-1).astype('f')


class Controller:
    def __init__(self, path):
        path=Path(path);self.net=None;self.forward={}
        with np.load(path/'forward.npz') as p:
            for arm in ('raw_euclidean','raw_metric','straight_euclidean','straight_metric','raw_shuffled'):
                self.forward[arm]=Forward(p[arm+'_w'],p[arm+'_mu'],p[arm+'_penalty'].item())
        self.inverse={}
        for enc in ('raw','straight'):
            ck=torch.load(path/(enc+'_inverse.pt'),map_location='cpu',weights_only=True)
            stats=[v.numpy() for v in ck['stats']]
            if ck['kind']=='ridge':reader=ck['coef'].numpy()
            else:
                reader=InverseNet(ck['width']);reader.load_state_dict(ck['state']);reader.eval()
            self.inverse[enc]=(stats,reader)

    def select(self,arm,current,goal,remaining,previous):
        # No simulator, recorded sequence, test candidate, physical state, task, or goal ID is accessible here.
        enc=arm.split('_')[0];z=current[enc];delta=goal[enc]-z
        if arm.endswith('_direct'):
            stat,reader=self.inverse[enc];x=inverse_vectors(z[None],delta[None],[remaining],stat)
            if isinstance(reader,np.ndarray):score=np.c_[x,np.ones(len(x),dtype='f')]@reader
            else:
                with torch.no_grad():score=reader(torch.from_numpy(x)).numpy()
            return [int(score.argmax())]
        key='raw_metric' if arm=='raw_openloop' else arm
        return self.forward[key].plan(delta,remaining,previous).tolist()
