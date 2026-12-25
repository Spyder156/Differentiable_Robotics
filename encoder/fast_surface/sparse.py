"""Deployable low-frequency DINO control with causal holding between expensive calls."""
import numpy as np
import torch
from student import DATA


class SparseStream:
    def __init__(self,assets,task,stride):
        self.assets=assets;self.state=assets.state(task);self.stride=stride
        self.raw=None;self.z=None;self.t=0

    def observe(self,image):
        if self.raw is None or self.t%self.stride==0:
            current=self.assets.vision_batch([image])[0]
            self.z=self.state.observe(current)
            self.raw=current
        else:
            s=self.state;a=self.assets
            s.ema=a.alpha*self.raw+(1-a.alpha)*s.ema
            s.encoded_inputs.append((s.ema-a.xmean)/a.xstd)
        self.t+=1
        return self.z


@torch.inference_mode()
def sparse_sequence(assets,row,stride):
    with np.load(DATA/'frozen_feats'/row['file']) as f:
        cls=f['cls'][::stride].astype('float32');grid=f['grid'][::stride].reshape(len(cls),-1).astype('float32')
        x=torch.as_tensor(np.concatenate((cls,grid),axis=1),device=assets.device)
    n=len(row['z']);ordinal=torch.arange(n,device=assets.device);held=x[ordinal//stride]
    # The same updated EMA and true absolute tick are supplied at real query times.
    ema=held[0];history=[]
    for v in held:
        ema=assets.alpha*v+(1-assets.alpha)*ema
        history.append(ema)
    inputs=(torch.stack(history)-assets.xmean)/assets.xstd
    mask=torch.ones((1,n),dtype=torch.bool,device=assets.device);tid=row['task']
    z=assets.surface(inputs[None],mask,words=assets.words[tid:tid+1],wmask=assets.wordmask[tid:tid+1])[0]
    return z[(ordinal//stride)*stride]

