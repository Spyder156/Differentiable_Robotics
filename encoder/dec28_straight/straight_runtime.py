"""Causal, stateless visual feature extraction before the goal-conditioned model."""
from pathlib import Path
import numpy as np
import torch
from straight_model import VisualEncoder


class VisualStream:
    def __init__(self,checkpoint,projection,device='cuda',source='raw'):
        self.device=torch.device(device);self.source=source
        with np.load(projection) as f:self.p={k:torch.as_tensor(v,device=device) for k,v in f.items()}
        self.encoder=None
        if checkpoint is not None:
            ck=torch.load(checkpoint,map_location=device,weights_only=True)
            self.encoder=VisualEncoder(ck['large']).to(device);self.encoder.load_state_dict(ck['encoder']);self.encoder.eval()

    def from_cells(self,cells,native=False):
        x=torch.as_tensor(cells,device=self.device,dtype=torch.float32)
        out=self.encoder(x) if self.encoder is not None else x
        return out if native else out[...,:32]

    def from_raw(self,visual,native=False):
        x=torch.as_tensor(visual,device=self.device,dtype=torch.float32)
        dim=768 if self.source=='raw' else 128;cls=768 if self.source=='raw' else 256;i=0 if self.source=='raw' else 2
        a=(x[...,:cls]-self.p['mu'+str(i)])@self.p['basis'+str(i)]
        b=(x[...,cls:].reshape(*x.shape[:-1],16,dim)-self.p['mu'+str(i+1)])@self.p['basis'+str(i+1)]
        return self.from_cells(torch.cat([a.unsqueeze(-2),b],-2).half().float(),native)

