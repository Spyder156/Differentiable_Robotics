"""A training-only latent timing prior for an ACT that always deploys on a fixed clock."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from policy import Actor,H,K

ROOT=Path('/workspace/dec28/clock/act_metric')
BASE=Path('/workspace/dec28/act_inputs')
DATA=Path('/workspace/dec28/options_data')
ARMS=('fixed','white','original','permuted')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
    temp=p.with_suffix('.part');temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(p)
def scales(projection):
    with np.load(projection) as d:
        scene=1/np.linalg.norm(d['basis2'],axis=0);reg=1/np.linalg.norm(d['basis3'],axis=0)
    native=torch.tensor(np.vstack([scene,np.tile(reg,(16,1))]),dtype=torch.float32)
    return native/native.square().mean().sqrt()
def permute(native):
    rng=np.random.default_rng(7853)
    def draw():
        while True:
            p=rng.permutation(32)
            if np.all(p!=np.arange(32)):return p
    s,r=draw(),draw();answer=torch.cat([native[0,s][None],native[1:,r]])
    if not torch.equal(native.flatten().sort().values,answer.flatten().sort().values):raise ValueError('Metric eigenvalues changed')
    return answer
def words(path):
    with np.load(path) as d:return torch.as_tensor((d['tokens']*d['mask'][...,None]).sum(1)/d['mask'].sum(1)[:,None],device='cuda',dtype=torch.float32)
class Timing(nn.Module):
    def __init__(self,metric):
        super().__init__();self.mix=nn.GRU(192,128,batch_first=True);self.deform=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,544,bias=False))
        nn.init.zeros_(self.deform[-1].weight);self.bias=nn.Parameter(torch.tensor(-1.4));self.gain=nn.Parameter(torch.tensor(2.))
        self.register_buffer('scale',metric.flatten())
    def forward(self,code,observed):
        hidden,_=self.mix(code.float());u=observed.flatten(-2).float()+self.deform(hidden)
        velocity=u.diff(dim=1)*self.scale
        signal=-F.cosine_similarity(velocity[:,:-1],velocity[:,1:],dim=-1,eps=1e-6)
        logits=self.bias+self.gain*F.pad(signal,(2,0));h=logits[:,H-1+6:H-1+14]
        log_continue=F.pad(F.logsigmoid(-h).cumsum(1),(1,0))
        return log_continue+F.pad(F.logsigmoid(h),(0,1)),u
class Model(nn.Module):
    def __init__(self,seed,arm):
        super().__init__();self.actor=Actor();self.actor.load_state_dict(torch.load(BASE/'models'/f'predictive_{seed}.pt',map_location='cpu',weights_only=True));m=scales(BASE/'data/projections.npz')
        self.timing=Timing(permute(m) if arm=='permuted' else torch.ones_like(m) if arm in ('white','fixed') else m)
    def forward(self,pack):
        v,inertia,q,prev,goal,truth=pack;n=len(v);a=self.actor
        with torch.autocast('cuda',dtype=torch.bfloat16):
            code=a.observe(v,q,prev,goal)
            h=torch.stack([code[:,i:i+H] for i in (0,*range(6,15))],dim=1)
            out,_,_=a.plan(h.flatten(0,1))
        y=out.float().reshape(n,10,K,7);target=(truth-a.am)/a.astd
        orig=F.smooth_l1_loss(y[:,0],target,reduction='none').mean(-1);cost=[]
        for j,split in enumerate(range(6,15)):
            replacement=F.smooth_l1_loss(y[:,1+j,:K-split],target[:,split:],reduction='none').mean(-1)
            cost.append((orig[:,:split].sum(1)+replacement.sum(1))/K)
        logprior,path=self.timing(code,inertia)
        return torch.stack(cost,1),logprior,path
def loss(cost,prior,arm):
    if arm=='fixed':return cost[:,4].mean()
    return (-.025*torch.logsumexp(prior-cost/.025,dim=1)).mean()
