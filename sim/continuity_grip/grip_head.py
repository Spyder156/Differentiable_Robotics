"""Causal gripper decoders conditioned on a live ACT policy."""
from collections import deque
import numpy as np
import torch
from torch import nn

INPUT=215
HISTORY=6
LOOK=8

class GripReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs=nn.Sequential(nn.Linear(INPUT,96),nn.LayerNorm(96),nn.GELU())
        self.memory=nn.GRU(192,96,batch_first=True)
        self.read=nn.Sequential(nn.Linear(192,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,2*LOOK))
    def forward(self,x):
        h=self.obs(x);delta=h-h[:,[0,0,1,2,3,4]]
        mem=self.memory(torch.cat((h,delta),-1))[0]
        return self.read(torch.cat([mem[:,-1],h[:,-1]],-1)).reshape(-1,2,LOOK)


def switch_prob(logits,kind):
    if kind=='state':
        prob=logits[:,:,0].softmax(dim=1)
        return prob[:,[1,0]]
    return logits[:,:,0].sigmoid()


class DeployedGrip:
    def __init__(self,checkpoint,device='cuda'):
        ck=torch.load(checkpoint,map_location=device,weights_only=True)
        self.net=GripReader().to(device).eval();self.net.load_state_dict(ck['state'])
        self.device=device;self.mu=ck['mu'];self.sd=ck['sd'];self.kind=ck['kind'];self.threshold=ck['threshold']
        self.reset()
    def reset(self):
        self.hist=deque(maxlen=HISTORY)
    @torch.inference_mode()
    def step(self,sensor192,q8,prev7,nominal7,age):
        components=[torch.as_tensor(a,device=self.device,dtype=torch.float32).reshape(-1) for a in (sensor192,q8,prev7,nominal7)]
        components.append(torch.tensor([age/10.],device=self.device))
        x=torch.cat(components)
        assert len(x)==INPUT and 0<=age<10
        self.hist.append(((x-self.mu)/self.sd).clamp(-8,8))
        pack=torch.stack([self.hist[0]]*(HISTORY-len(self.hist))+list(self.hist))[None]
        prior=int(components[2][-1]>0)
        p=switch_prob(self.net(pack),self.kind)[0,prior].item()
        return 1. if (bool(prior)^(p>self.threshold[prior])) else -1.
