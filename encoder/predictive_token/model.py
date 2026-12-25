"""A predictive action token and a shared representation for motor decoding and stopping."""
import torch
from torch import nn
from torch.nn import functional as F


def turns(path):
    times=torch.arange(path.size(1),device=path.device)
    values=[]
    for lag in (2,4):
        mid=path[:,(times-lag).clamp_min(0)]
        before=path[:,(times-2*lag).clamp_min(0)]
        a,b=mid-before,path-mid
        length=a.norm(dim=-1)*b.norm(dim=-1)
        values.append(((length-(a*b).sum(-1))/(2*length+1.e-5)).clamp(0,1))
    return torch.stack(values).mean(0)


class PredictiveToken(nn.Module):
    def __init__(self,mode='geometry'):
        super().__init__()
        self.mode=mode
        self.register_buffer('mean',torch.zeros(271))
        self.register_buffer('std',torch.ones(271))
        self.observe=nn.Sequential(nn.Linear(271,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64))
        self.history=nn.GRU(64,64,batch_first=True)
        self.launch=nn.Sequential(nn.Linear(64+70,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,64))
        self.imagine=nn.GRU(7,64,batch_first=True)
        self.world=nn.Linear(64,264)
        self.compare=nn.Sequential(nn.Linear(64+64+264+7,96),nn.LayerNorm(96),nn.SiLU())
        self.update=nn.GRU(96,64,batch_first=True)
        self.latent=nn.Sequential(nn.Linear(64,48),nn.LayerNorm(48),nn.Tanh())
        self.read_world=nn.Linear(48,264)
        self.read_action=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,7))

    def normalize(self,z,q,prev):
        x=torch.cat((z,q,prev),-1)
        return ((x-self.mean)/self.std).clamp(-7,7)

    def forward(self,z,q,prev,plan):
        x=self.normalize(z,q,prev)
        p=((plan-self.mean[-7:])/self.std[-7:]).clamp(-7,7)
        obs=self.observe(x)
        context=self.history(obs[:,:16])[1].squeeze(0)
        start=self.launch(torch.cat((context,p.flatten(1)),1))
        imagined=self.imagine(p,start[None])[0]
        predicted=x[:,15:16,:264]+self.world(imagined)
        count=x.shape[1]-15
        expected=torch.cat((x[:,15:16,:264],predicted),1)[:,:count]
        reference=torch.cat((start[:,None],imagined),1)[:,:count]
        # At time s+d, the current observation has seen exactly d issued controls.
        measured=x[:,15:,:264]
        planned=torch.cat((p,p[:,-1:]),1)[:,:count]
        inp=self.compare(torch.cat((obs[:,15:],reference,measured-expected,planned),-1))
        h=self.latent(self.update(inp,context[None])[0])
        action=self.read_action(torch.cat((h[:,:-1],h[:,1:]-h[:,:-1]),-1))
        return h,predicted,self.read_world(h),action

    def scores(self,*args):
        path=self(*args)[0]
        return 4*path[...,0] if self.mode=='free' else 8*(turns(path)-.45)

    def logits(self,*args):
        ages=torch.arange(6,10,device=args[0].device)
        return self.scores(*args)[:,ages]+.55*(ages-8)

    def auxiliary(self,z,q,prev,expert):
        token,pred,decoded,action=self(z,q,prev,expert)
        target=self.normalize(z,q,prev)[:,15:,:264]
        real=((expert-self.mean[-7:])/self.std[-7:]).clamp(-7,7)
        # Balance perception and proprioception independently of their widths.
        def world_loss(a,b):
            return .5*(F.smooth_l1_loss(a[...,:256],b[...,:256])+F.smooth_l1_loss(a[...,256:],b[...,256:]))
        return world_loss(pred,target[:,1:])+ .5*world_loss(decoded,target)+.5*F.smooth_l1_loss(action,real)
