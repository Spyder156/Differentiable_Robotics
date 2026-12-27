"""Within-plan ACT feedback. Every feature is available when that command is issued."""
from pathlib import Path
import hashlib,json
import torch
from torch import nn
from torch.nn import functional as F
from joint import System

ROOT=Path('/dev/shm/dec28_corrective')
SOURCE=Path('/workspace/aktok/dec28_corrective/source')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(path,obj):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(obj,indent=2));temp.replace(path)
def parent(root,seed):
    src=root/'models'/f'joint_{seed}.pt';expected=json.loads((root/'data/registration.json').read_text())['parent'][str(seed)]
    if sha(src)!=expected:raise ValueError('ACT checkpoint changed')
    net=System('joint').cuda().eval();net.load_state_dict(torch.load(src,weights_only=True)['weights']);return net

class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('vmean',torch.zeros(544));self.register_buffer('basis',torch.zeros(544,32));self.register_buffer('vstd',torch.ones(32))
        self.predict=nn.Sequential(nn.Linear(72,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,32))
        self.correct=nn.Sequential(nn.Linear(144,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,7))
        nn.init.zeros_(self.correct[-1].weight);nn.init.zeros_(self.correct[-1].bias)
    def project(self,cells):return ((cells.flatten(-2)-self.vmean)@self.basis)/self.vstd
    def common(self,v0,q0,expected_q,stale,mean_command,age):
        ph=F.one_hot(age,10).float()
        return torch.cat([v0,q0,expected_q-q0,stale,mean_command,ph],-1)
    def forecast(self,context):return context[:,:32]+self.predict(context)
    def forward(self,context,expected_v,expected_q,v,q,method):
        obs=torch.cat([v-expected_v,q-expected_q],-1) if method!='direct' else torch.cat([v,q],-1)
        if method=='zero':obs=torch.zeros_like(obs)
        return self.correct(torch.cat([context,expected_v,obs],-1))
def native(raw):
    return torch.cat([raw[...,:6].clamp(-1,1),torch.where(raw[...,6:]>0,1.,-1.)],-1)
