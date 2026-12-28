"""Goal-conditioned attention on observed history, with geometric and direct timing heads."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from arclength import support

V=2304
LAGS=(-40,-32,-24,-16,-12,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1,0)
HORIZONS=(1,4,8,16)
MODES=('causal_direct','causal_turn','prefix_direct','prefix_turn','physical_direct','physical_turn',
       'retrieval_direct','retrieval_turn','predictive_surprise','arc_direct','arc_turn','prefix_stopgrad','prefix_shuffle')

@dataclass(frozen=True)
class Design:
    causal:bool
    patches:bool
    dynamics:bool
    rule:str

def design(name):
    if name not in MODES:raise ValueError(name)
    group,rule=name.split('_')
    if rule in ('stopgrad','shuffle'):rule='turn'
    return Design(group=='causal',group=='retrieval',group in ('physical','predictive','retrieval','arc'),rule)

class Mixer(nn.Module):
    def __init__(self,name,width=192,layers=3):
        super().__init__()
        self.name=name;self.cfg=design(name);self.width=width
        self.register_buffer('arc_radius',torch.tensor(1.))
        self.image=nn.Linear(V,width)
        self.sensor=nn.Linear(15,width)
        self.time=nn.Linear(7,width)
        self.goal=nn.Sequential(nn.Linear(512,width),nn.LayerNorm(width))
        self.held_plan=nn.Sequential(nn.Linear(70,width),nn.LayerNorm(width))
        if self.cfg.patches:
            self.patch=nn.Linear(128,width)
            self.patch_xy=nn.Parameter(torch.randn(16,width)*.015)
            self.read_patches=nn.MultiheadAttention(width,6,batch_first=True)
            self.read_norm=nn.LayerNorm(width)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,6,3*width,dropout=0.,
            batch_first=True,norm_first=True,activation='gelu') for _ in range(layers)])
        self.finish=nn.LayerNorm(width)
        self.enrich=nn.Linear(width,V,bias=False)
        self.axis=nn.Linear(width,V,bias=False)
        self.offset=nn.Parameter(torch.tensor(0.))
        self.gain=nn.Parameter(torch.tensor(1.))
        self.oriented=nn.Parameter(torch.tensor(0.))
        self.direct=nn.Sequential(nn.Linear(width*2,96),nn.GELU(),nn.Linear(96,1))
        self.sequence=nn.Sequential(nn.Linear(width,192),nn.GELU(),nn.Linear(192,2*10*7))
        self.action_trace=nn.GRU(7,64,batch_first=True)
        self.motion=nn.Sequential(nn.Linear(width+64+2,256),nn.GELU(),nn.Linear(256,V+8))
        self.motion_context=nn.Linear(V,width,bias=False)

    @staticmethod
    def time_features(t):
        elapsed=t-t[:,:1];dt=t-t.roll(1,1);dt=dt.clone();dt[:,0]=0
        return torch.stack([elapsed,dt,torch.log1p(elapsed.clamp_min(0)),elapsed.sin(),elapsed.cos(),
                            (4*elapsed).sin(),(4*elapsed).cos()],-1)

    def encode(self,v,qprev,time,goal,plan,return_attention=False):
        n=v.shape[1];valid=torch.ones_like(time,dtype=torch.bool)
        valid[:,1:]=time[:,1:]>time[:,:-1]
        ti=self.time(self.time_features(time));gt=self.goal(goal);pt=self.held_plan(plan.flatten(1))
        x=self.image(v)+self.sensor(qprev)+ti
        attn=None
        if self.cfg.patches:
            patches=self.patch(v[:,:,256:].reshape(v.shape[0],n,16,128))
            patches=(patches+self.patch_xy[None,None]+ti[:,:,None]).flatten(1,2)
            q=self.read_norm(x+gt[:,None])
            h,attn=self.read_patches(q,patches,patches,key_padding_mask=~valid.repeat_interleave(16,1),
                need_weights=return_attention,average_attn_weights=True)
            x=x+h
        x=torch.cat([gt[:,None],pt[:,None],x],1)
        mask=torch.triu(torch.ones(n+2,n+2,device=x.device,dtype=torch.bool),diagonal=1) if self.cfg.causal else None
        pad=~F.pad(valid,(2,0),value=True)
        for block in self.blocks:x=block(x,src_mask=mask,src_key_padding_mask=pad)
        h=self.finish(x[:,2:]);z=v+self.enrich(h)
        return h,z,attn

    def forecast(self,h,z,actions,seconds,indices):
        memory=h+self.motion_context(z)
        act=self.action_trace(actions)[0][:,indices]
        lag=seconds[:,:,None]
        scale=torch.cat([lag,torch.log1p(lag)],-1)
        velocity=self.motion(torch.cat([memory[:,None].expand(-1,len(indices),-1),act,scale],-1))
        return velocity*lag

    def forward(self,v,qprev,time,goal,plan):
        h,z,_=self.encode(v,qprev,time,goal,plan)
        x=z[:,-2]-z[:,-3];y=z[:,-1]-z[:,-2]
        a=F.normalize(x,dim=-1,eps=1e-5);b=F.normalize(y,dim=-1,eps=1e-5)
        ok=(x.norm(dim=-1)>1e-5)&(y.norm(dim=-1)>1e-5)
        change=(b-a)*ok[:,None];turn=.5*change.norm(dim=-1)
        if self.name.startswith('arc_'):
            change,turn,_=support(z,time,self.arc_radius)
        # A turn is measured in all coordinates. z includes the current task's context.
        if self.cfg.rule=='turn':
            timing=turn.detach() if self.name=='prefix_stopgrad' else turn
            score=self.offset+F.softplus(self.gain)*(timing-.5)
            if self.cfg.dynamics and not self.name.startswith('arc_'):
                heading=F.normalize(self.axis(h[:,-1]),dim=-1)
                score=score+self.oriented*(change*heading).sum(-1)*(math.sqrt(V)/2)
        elif self.cfg.rule=='direct':
            last=h[:,-1]+self.motion_context(z[:,-1])
            delta=h[:,-1]-h[:,-2]+self.motion_context(z[:,-1]-z[:,-2])
            if self.name=='arc_direct':delta=delta+self.motion_context(change*math.sqrt(V))
            score=self.direct(torch.cat([last,delta],-1)).squeeze(-1)
        else:
            previous,old,_=self.encode(v[:,:-1],qprev[:,:-1],time[:,:-1],goal,plan)
            dt=(time[:,-1:]-time[:,-2:-1]).clamp_min(.0001)
            prediction=self.forecast(previous[:,-1],old[:,-1],qprev[:,-1:,8:],dt,[0])[:,0,:V]
            residual=v[:,-1]-v[:,-2]-prediction
            magnitude=residual.square().mean(-1).clamp_min(1e-10).sqrt()
            axis=F.normalize(self.axis(h[:,-1]),dim=-1)
            score=self.offset+F.softplus(self.gain)*magnitude+self.oriented*(residual*axis).sum(-1)
        return score,turn,self.sequence(h[:,-1]).reshape(-1,2,10,7),h[:,-1],z[:,-1]


def check():
    torch.manual_seed(27);torch.set_num_threads(2)
    v=torch.randn(2,16,V);s=torch.randn(2,16,15)
    t=torch.arange(16)[None].expand(2,-1).float()/20;goal=torch.randn(2,512);plan=torch.randn(2,10,7)
    result={}
    for name in MODES:
        net=Mixer(name,width=48,layers=1).eval()
        y=net(v,s,t,goal,plan);alter=v.clone();alter[:,-1]*=-1
        with torch.no_grad():
            h=net.encode(v,s,t,goal,plan)[1];changed=net.encode(alter,s,t,goal,plan)[1]
        delta=float((h[:,:-1]-changed[:,:-1]).abs().max())
        if name.startswith('causal'):assert delta<2e-5
        else:assert delta>1e-5
        dt=torch.tensor(HORIZONS)[None].expand(2,-1)/20
        forecast=net.forecast(y[3],y[4],torch.randn(2,16,7),dt,[k-1 for k in HORIZONS])
        assert forecast.shape==(2,4,V+8) and y[2].shape==(2,2,10,7)
        (y[0].mean()+forecast.abs().mean()+y[2].square().mean()).backward()
        assert torch.isfinite(net.image.weight.grad).all()
        result[name]=round(delta,5)
    print('Earlier-token change after altering last observed frame',result)

if __name__=='__main__':check()
