"""Causal visually driven posterior and innovation channels with a streaming equivalent."""
import torch
from torch import nn


WIDTH = 192
INNOVATION = 64


def affine_scan(a, b):
    """Solve y[t] = a[t] y[t-1] + b[t] with y[-1] = 0."""
    stride = 1
    while stride < b.shape[1]:
        b = torch.cat((b[:, :stride], b[:, stride:] + a[:, stride:] * b[:, :-stride]), dim=1)
        a = torch.cat((a[:, :stride], a[:, stride:] * a[:, :-stride]), dim=1)
        stride *= 2
    return b


def initial_zero(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:]), dim=1)


class VisualState(nn.Module):
    def __init__(self, delta_scale):
        super().__init__()
        self.register_buffer('delta_scale',delta_scale.float().clamp_min(.012))
        self.observation=nn.Sequential(nn.Linear(2*WIDTH,128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128,128), nn.GELU())
        self.gates=nn.Linear(128,3*WIDTH)
        self.innovation=nn.Sequential(nn.Linear(WIDTH+128,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,INNOVATION),nn.Tanh())
        self.goal=nn.Sequential(nn.Linear(512,64),nn.Tanh())
        self.command=nn.Sequential(nn.Linear(WIDTH+INNOVATION+64,160),nn.LayerNorm(160),nn.GELU(),nn.Linear(160,7))
        self.physical=nn.Sequential(nn.Linear(INNOVATION,96),nn.GELU(),nn.Linear(96,7))
        nn.init.zeros_(self.gates.weight);nn.init.zeros_(self.gates.bias)

    def parameters_at(self, x, dx):
        h=self.observation(torch.cat((x, (dx/self.delta_scale).clamp(-8,8)),-1))
        a,b,r=self.gates(h).sigmoid().chunk(3,-1)
        return h, .06+.55*a, .025+.50*b, .75*r

    def forward(self,x):
        dx=torch.cat((torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]),1)
        h,a,b,carry=self.parameters_at(x,dx)
        v=affine_scan(1-b,b*dx)
        obs=a*x+(1-a)*carry*v
        p=affine_scan(initial_zero(1-a),torch.cat((x[:,:1],obs[:,1:]),1))
        prior=torch.cat((x[:,:1],p[:,:-1]),1)+carry*v
        residual=(x-prior)/self.delta_scale
        feature=self.innovation(torch.cat((residual.clamp(-8,8),h),-1))
        innov=affine_scan(torch.full_like(feature,.65),torch.cat((feature[:,:1],.35*feature[:,1:]),1))
        return p,innov

    def step(self,x,state=None):
        """Consume a single projected observation. State is private to each camera stream."""
        if state is None:prev=x;p=x;v=torch.zeros_like(x)
        else:prev,p,v,last_innovation=state
        dx=x-prev;h,a,b,carry=self.parameters_at(x,dx)
        v=(1-b)*v+b*dx;prior=p+carry*v;p=prior+a*(x-prior)
        observation=self.innovation(torch.cat((((x-prior)/self.delta_scale).clamp(-8,8),h),-1))
        innovation=observation if state is None else .65*last_innovation+.35*observation
        return p,innovation,(x,p,v,innovation)

    @staticmethod
    def representation(p,innovation,part):
        if part=='posterior':return p
        if part=='innovation':return innovation
        if part=='joint':return torch.cat((p,.28*innovation),-1)
        raise ValueError(part)

    def actions(self,p,i,goal):
        g=self.goal(goal)[:,None].expand(-1,p.shape[1],-1)
        return self.command(torch.cat((p,i,g),-1))
