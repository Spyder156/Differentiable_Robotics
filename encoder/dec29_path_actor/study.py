import hashlib,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from policy import H,K,W,Actor
from straight_model import VisualEncoder

ROOT=Path('/workspace/aktok/dec29_path_actor')
DATA=Path('/dev/shm/dec27_repr')
PHASES=tuple(range(6,15))
SCHEDULE=('geometry','direct','fixed','prior','geometry_fixed','geometry_previous','geometry_zero')
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def words():
    with __import__('numpy').load(ROOT/'inputs/text_clip.npz') as d:v=(d['tokens']*d['mask'][...,None]).sum(1)/d['mask'].sum(1)[:,None]
    return torch.tensor(v,device='cuda',dtype=torch.float32)
def frozen(seed):
    a=Actor().cuda().eval();a.load_state_dict(torch.load(ROOT/'inputs'/f'predictive_{seed}.pt',weights_only=True));a.requires_grad_(False);return a
def image():
    v=VisualEncoder(False).cuda().eval();v.load_state_dict(torch.load(ROOT/'inputs/predictive.pt',weights_only=True)['encoder']);return v.requires_grad_(False)
class PathActor(nn.Module):
    def __init__(self,mode,basis,mean):
        super().__init__();self.mode=mode
        self.cam=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,32))
        self.mix=nn.Sequential(nn.Linear(W*3,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,W))
        self.enc=nn.Sequential(nn.Linear(W+140,128),nn.GELU(),nn.Linear(128,140))
        self.dec=nn.Linear(140,140,bias=False);self.feedback=nn.Sequential(nn.Linear(W+140+1,96),nn.GELU(),nn.Linear(96,7))
        self.register_buffer('basis',basis);self.register_buffer('mean',mean)
        for mod in (self.cam,self.mix,self.enc,self.feedback):
            nn.init.zeros_(mod[-1].weight);nn.init.zeros_(mod[-1].bias)
        nn.init.zeros_(self.dec.weight)
        self.bias=nn.Parameter(torch.tensor(-.75));self.gain=nn.Parameter(torch.tensor(2.0))
        self.scalar=nn.Linear(2*W,1)
        nn.init.normal_(self.scalar.weight,std=.01);nn.init.zeros_(self.scalar.bias)
    def observe(self,vision,s,q,p,goal,actor):
        return actor.observe(vision+.1*self.cam(vision),q,p,goal).float()
    def mixed(self,sensor):
        s1=torch.cat([sensor[:,:1],sensor[:,:-1]],1);s2=torch.cat([s1[:,:1],s1[:,:-1]],1)
        return sensor+.25*self.mix(torch.cat([sensor,sensor-s1,s1-s2],-1))
    def score(self,m):
        v=m.diff(dim=1);turn=(1-F.cosine_similarity(v[:,1:],v[:,:-1],dim=-1,eps=1e-6))*.5
        turn=F.pad(turn,(2,0));diff=F.pad(v,(0,0,1,0))
        # Arccos is monotonic in this turn statistic. All 192 learned coordinates contribute.
        return self.bias+(self.gain*(turn-.5) if self.mode!='direct' else self.scalar(torch.cat([m,diff],-1)).squeeze(-1)),turn
    def issue(self,history,a):
        with torch.autocast('cuda',dtype=torch.bfloat16):p,_,_=a.plan(history)
        p=p.float().flatten(-2);raw=(p-self.mean)@self.basis
        return raw+.15*self.enc(torch.cat([raw,history[:,-1]],1))
    def decode(self,tok):return (tok@self.basis.T+self.mean+.15*self.dec(tok)).unflatten(-1,(K,7))
    def correction(self,tok,change,age):
        z=torch.cat([change,tok.expand(*change.shape[:-1],140),age.expand(*change.shape[:-1],1)/20],-1)
        return .22*torch.tanh(self.feedback(z))*(age>0)
    def forward(self,pack,a):
        vis,q,prev,goal,y=pack;z=self.observe(vis,None,q,prev,goal,a);m=self.mixed(z)
        # Two prehistory frames initialize the finite causal mixer before the six ACT context frames.
        shift=2;hist=torch.stack([m[:,shift+j:shift+j+H] for j in (0,*PHASES)],1);b=len(y)
        tok=self.issue(hist.flatten(0,1),a).view(b,10,140);seq=self.decode(tok);first=shift+H-1
        now=m[:,first:first+K];age=torch.arange(K,device=m.device).view(1,-1,1)
        firstplan=seq[:,0]+self.correction(tok[:,0,None],now-now[:,:1],age)
        loss0=F.smooth_l1_loss(firstplan,y,reduction='none').mean(-1)
        costs=[]
        for i,j in enumerate(PHASES,1):
            n=K-j;nxt=seq[:,i,:n]+self.correction(tok[:,i,None],now[:,j:]-now[:,j:j+1],age[:,:n])
            loss1=F.smooth_l1_loss(nxt,y[:,j:],reduction='none').mean(-1)
            costs.append((loss0[:,:j].sum(1)+loss1.sum(1))/K)
        logits,turn=self.score(m);return torch.stack(costs,1),logits[:,first+6:first+14],turn[:,first:first+K],tok
def marginal(cost,logit,mode):
    if mode=='fixed':return cost[:,4].mean()
    logp=F.pad(F.logsigmoid(-logit).cumsum(1),(1,0))+F.pad(F.logsigmoid(logit),(0,1))
    return (-.025*torch.logsumexp(logp-cost/.025,1)).mean()
