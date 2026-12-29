"""A persistent correction token for the frozen ACT's existing ordered-action decoder."""
import math
import torch
from torch import nn

class Intention(nn.Module):
    """The shared base is supplied by the caller, so its immutable weights are never duplicated."""
    def __init__(self,width=192):
        super().__init__()
        self.register_buffer("periods",torch.tensor([8.,23.,61.,151.]))
        self.clock=nn.Sequential(nn.Linear(11,48),nn.SiLU(),nn.Linear(48,48))
        self.context=nn.Sequential(nn.LayerNorm(2*width+31+48),nn.Linear(2*width+31+48,384),
                                   nn.GELU(),nn.LayerNorm(384),nn.Linear(384,width))
        self.token=nn.Parameter(torch.randn(width)*.02)
        self.queries=nn.Linear(width,width);self.latent=nn.Linear(width,width)
        self.film=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width))
        self.residual=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Linear(128,7))
        self.hand=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,96),nn.GELU(),nn.Linear(96,3))
        for layer in (self.queries,self.latent,self.film[-1],self.residual[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,base,memory,onset,q,q0,prev,age,active=True):
        if not active:
            y,_,_=base.plan(memory)
            return y,None
        age=age.float().reshape(-1,1);phase=age*2*math.pi/self.periods
        clock=self.clock(torch.cat([phase.sin(),phase.cos(),age/250,torch.log1p(age)/6,(age/20).tanh()],-1))
        qs=base.qs.clamp_min(.005);state=(q-base.qm)/qs;origin=(q0-base.qm)/qs
        current=torch.cat([memory[:,-1].float(),onset.float(),state,origin,(q-q0)/qs,prev,clock],-1)
        intention=self.context(current)+self.token
        latent=base.latent(memory.new_zeros(len(memory),32))+self.latent(intention)
        query=base.query[None]+self.queries(intention)[:,None]
        hidden=base.decoder(query,torch.cat((memory,latent[:,None]),dim=1))
        g,b=self.film(intention).chunk(2,-1)
        routed=hidden*(1+.25*g[:,None].tanh())+b[:,None]
        return base.action(hidden)+self.residual(routed),self.hand(routed)

def load(path,device="cuda"):
    obj=torch.load(path,weights_only=True,map_location="cpu");m=Intention(obj["width"])
    m.load_state_dict(obj["state"]);return m.to(device).eval()
