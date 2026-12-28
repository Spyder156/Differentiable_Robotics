"""Exact expected ordered action loss under causal boundaries in an observed motion block."""
from dataclasses import asdict
import torch
from torch import nn
from torch.nn import functional as F
from actor import AttentionActor,Config

CANDIDATES=(2,4,6,8,10)
METHODS=('fixed','direct','turn','inertial_turn','detached_turn')
SEEDS=(11,22,33)
class JointActor(AttentionActor):
    def __init__(self,method,config=None,demo_hz=20.):
        super().__init__(config or Config(kind='bidi',history=8,horizon=10,width=144,layers=2))
        self.method=method
        self.demo_hz=float(demo_hz)
        w=self.cfg.width
        self.expand=nn.Linear(w,2304,bias=False)
        self.gather=nn.Linear(2304,w,bias=False)
        self.integrate=nn.LayerNorm(w)
        self.boundary=nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,1))
        self.cut_bias=nn.Parameter(torch.tensor(-1.4))
        self.cut_gain=nn.Parameter(torch.tensor(2.))
        self.delta=nn.Sequential(nn.Linear(w+7*4+1,w*2),nn.SiLU(),nn.Linear(w*2,2304+8))
    def observe(self,z,q,prev,tick,lang):
        h=self.mix(z,q,prev,tick,lang)
        # The same enriched states are read by both the decoder and the geometric cutter.
        enriched=(z-self.vm)/self.vs+self.expand(h)
        memory=self.integrate(h+self.gather(enriched))
        return memory,enriched
    def hazard(self,memory,z):
        incoming=F.normalize(z[:,-2]-z[:,-3],dim=-1,eps=1e-5)
        outgoing=F.normalize(z[:,-1]-z[:,-2],dim=-1,eps=1e-5)
        bend=.5*(outgoing-incoming).float().norm(dim=-1)
        if self.method=='direct':
            boundary=self.boundary(torch.cat([memory[:,-1],memory[:,-1]-memory[:,-2]],-1)).flatten()
        else:
            evidence=bend.detach() if self.method=='detached_turn' else bend
            boundary=self.cut_bias+F.softplus(self.cut_gain)*(evidence-.5)
        return boundary,bend
    def predict_displacement(self,memory,actions):
        result=[]
        for k in (1,4):
            observed=actions[:,:4].clone();observed[:,k:]=0
            dt=observed.new_full((len(observed),1),k/self.demo_hz)
            velocity=self.delta(torch.cat([memory[:,-1],observed.flatten(1),dt],-1))
            result.append(velocity*dt)
        return torch.stack(result,1)

def distribution(logits,method):
    # One optional boundary per block. Marginalize all possible decisions exactly.
    if method=='fixed':
        w=torch.zeros_like(logits);w[:,2]=1;return w
    p=logits[:,:-1].float().sigmoid()
    survive=torch.cat([torch.ones_like(p[:,:1]),1-p],1).cumprod(1)
    return torch.cat([survive[:,:-1]*p,survive[:,-1:]],1)

def ordered_cost(plans,target):
    # plans[B,6,10,7] contains an ordered candidate at t=0 and each eligible refresh.
    costs=[]
    for i,k in enumerate(CANDIDATES):
        together=torch.cat([plans[:,0,:k],plans[:,i+1,:12-k]],1)
        arm=F.smooth_l1_loss(together[:,:,:6],target[:,:,:6],reduction='none').mean((1,2))
        jaw=F.smooth_l1_loss(together[:,:,6],target[:,:,6],reduction='none').mean(1)
        costs.append((6*arm+jaw)/7)
    return torch.stack(costs,-1)

def check():
    torch.manual_seed(11);x=torch.randn(3,5,requires_grad=True);w=distribution(x,'turn')
    assert torch.allclose(w.sum(1),torch.ones(3))
    p=torch.zeros(3,6,10,7,requires_grad=True);y=torch.randn(3,12,7)
    cost=ordered_cost(p,y);assert cost.shape==(3,5)
    ((cost+torch.arange(5).float())*w).sum().backward()
    assert x.grad[:,:-1].abs().sum()>0 and p.grad.abs().sum()>0
    m=JointActor('turn');z=torch.randn(2,8,2304);q=torch.randn(2,8,8);a=torch.randn(2,8,7)
    t=torch.arange(8).repeat(2,1);g=torch.randn(2,512)
    h,z=m.observe(z,q,a,t,g);boundary,bend=m.hazard(h,z)
    (-boundary.mean()).backward();assert m.expand.weight.grad.norm()>0
    print('All five probabilities sum to one. Timing receives gradients in the enriched coordinates.')
if __name__=='__main__':check()
