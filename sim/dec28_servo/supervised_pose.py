"""Supervised visual displacement and source-identified kinematics; all live inputs are images."""
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from adaptive import nearby
from control import Controller


class Coordinates(nn.Module):
    def __init__(self):
        super().__init__()
        self.direct=nn.Linear(544,4);self.nonlin=nn.Sequential(nn.Linear(544,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,4))

    def forward(self,z):return self.direct(z)+self.nonlin(z)


class PoseServo(Controller):
    def __init__(self,root):
        super().__init__(root.parent)
        with np.load(root/'pose.npz') as f:self.bank={k:f[k] for k in f.files};self.k=int(self.bank['neighbors'])
        ck=torch.load(root/'coordinate_net.pt',map_location='cpu',weights_only=True);self.coord=Coordinates();self.coord.load_state_dict(ck);self.coord.eval()
        self.menu={n:np.asarray(list(product(range(7),repeat=n)),dtype=np.int8) for n in range(1,5)}
        self.kind=str(self.bank['kind'].item());self.cache={}

    def qcam(self,z):
        p=self.bank;x=(z-p['vision_mean'])*p['vision_inverse_sd']
        if self.kind=='ridge':return (x@p['lin'])*p['q_scale']
        with torch.inference_mode():return self.coord(torch.from_numpy(x.astype('f'))).numpy()*p['q_scale']

    def select(self,arm,current,goal,remaining,previous):
        if arm in ('raw_metric','raw_direct'):return super().select(arm,current,goal,remaining,previous)
        # The physical catalog is estimated from other source scenes. Live physical sensors are never passed here.
        z=current['raw'];zg=goal['raw'];B=self.bank;delta=self.qcam(zg)-self.qcam(z);jj=nearby(z,B['starts'],B['vision_inverse_sd'],self.k)
        effects=B['effects'][jj].mean(0);seq=self.menu[remaining];prior=np.c_[np.full(len(seq),previous,int),seq[:,:-1]]
        dxyz=np.cumsum(effects[seq,(seq==prior).astype(int),:3],axis=1)
        # Jaw motion is state dependent and has a mechanical stop. Fit open/close dynamics on source q pairs only.
        jaw_now=float(z@B['jaw_slope']+B['jaw_bias']);jaw_now=np.clip(jaw_now,*B['jaw_bounds']);jaw=np.full(len(seq),jaw_now);jaws=[]
        for t in range(remaining):
            dynamics=B['jaw_coeff'][(seq[:,t]==1).astype(int)];jaw=np.clip(dynamics[:,0]*jaw+dynamics[:,1],*B['jaw_bounds']);jaws.append(jaw-jaw_now)
        pred=np.concatenate([dxyz,np.array(jaws).T[:,:,None]],axis=-1);err=(pred-delta[None,None])**2
        # XYZ norm and jaw error both have the same registered 5-mm tolerance.
        cost=err[:,-1].sum(1)+.03*err[:,:-1].sum((1,2))/max(1,remaining-1)
        return seq[np.argmin(cost)].tolist()
