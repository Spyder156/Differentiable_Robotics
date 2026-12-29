"""Bounded invertible coordinate change in the complete frozen v1c feature space."""
import torch
from torch import nn
from torch.nn import functional as F
from strong import StrongActor


class RegionalChart(nn.Module):
    """Two shared channel shears and a positive diagonal map in each 128-vector."""
    def __init__(self):
        super().__init__()
        self.left=nn.Parameter(torch.zeros(64,64))
        self.right=nn.Parameter(torch.zeros(64,64))
        self.gain=nn.Parameter(torch.zeros(128))

    def parameters_of_map(self):
        def bounded(raw):
            return .75*raw/(1+raw.square().sum()).sqrt()
        return bounded(self.left),bounded(self.right),(.3*self.gain.tanh()).exp()

    def forward(self,x,inverse=False):
        with torch.autocast(device_type=x.device.type,enabled=False):
            a,b,s=self.parameters_of_map()
            c=x.reshape(*x.shape[:-1],18,128).float()
            if inverse:
                v,u=(c/s).chunk(2,dim=-1)
                y=v-F.linear(u,b).tanh()
                z=u-F.linear(y,a).tanh()
                return torch.cat((y,z),-1).reshape_as(x)
            y,z=c.chunk(2,dim=-1)
            u=z+F.linear(y,a).tanh()
            v=y+F.linear(u,b).tanh()
            return (torch.cat((v,u),-1)*s).reshape_as(x)


class ChartActor(StrongActor):
    def __init__(self,rule):
        super().__init__(rule)
        self.chart=RegionalChart()

    def observe(self,z,q,prev,tick,lang):
        standardized=(z-self.vm)/self.vs
        # This residual form preserves the original floating-point inputs at identity.
        remapped=z+self.vs*(self.chart(standardized)-standardized)
        return super().observe(remapped,q,prev,tick,lang)
