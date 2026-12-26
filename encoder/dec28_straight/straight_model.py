"""Image-only spatial encoder and a separate action-conditioned predictive model."""
import torch
from torch import nn
from torch.nn import functional as F


class VisualEncoder(nn.Module):
    def __init__(self,large=False):
        super().__init__()
        self.width=96 if large else 32
        hidden=128 if large else 64
        self.lift=nn.Linear(32,hidden)
        self.location=nn.Parameter(torch.randn(17,hidden)*.02)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(hidden,4,hidden*3,dropout=0.,batch_first=True,norm_first=True,activation='gelu') for _ in range(2 if large else 0)])
        self.patch=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,self.width))
        self.query=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,1))
        self.scene=nn.Sequential(nn.LayerNorm(hidden*2),nn.Linear(2*hidden,hidden),nn.GELU(),nn.Linear(hidden,self.width))
        self.expand=nn.Linear(32,self.width-32,bias=False) if large else None

    def forward(self,x):
        shape=x.shape[:-2];x=x.reshape(-1,17,32);h=self.lift(x)+self.location
        for block in self.layers:h=block(h)
        patch=self.patch(h[:,1:])
        pooled=(self.query(h[:,1:]).softmax(1)*h[:,1:]).sum(1)
        scene=self.scene(torch.cat([h[:,0],pooled],-1))
        base=x if self.expand is None else torch.cat([x,self.expand(x)],-1)
        out=base+torch.cat([scene[:,None],patch],1)
        return out.reshape(*shape,17,self.width)


class World(nn.Module):
    def __init__(self,large=False):
        super().__init__();self.encoder=VisualEncoder(large);w=self.encoder.width
        self.act=nn.Sequential(nn.Linear(29,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,48))
        self.context=nn.Sequential(nn.LayerNorm(w*2),nn.Linear(w*2,64))
        self.cell=nn.GRUCell(w+64+48,96 if large else 64)
        self.delta=nn.Linear(self.cell.hidden_size,w)

    def advance(self,z,actions,hidden):
        b,n,w=z.shape
        global_context=self.context(torch.cat([z[:,0],z[:,1:].mean(1)],1))[:,None].expand(-1,n,-1)
        a=self.act(actions)[:,None].expand(-1,n,-1)
        hidden=self.cell(torch.cat([z,global_context,a],-1).reshape(b*n,-1),hidden)
        return z+self.delta(hidden).reshape(b,n,w),hidden

    def predict(self,z,actions):
        h=None;y=None;pred=[]
        for t in range(actions.shape[1]):
            # Four observed images followed by open-loop action-conditioned rollout.
            y,h=self.advance(z[:,t] if t<4 else y,actions[:,t],h)
            if t>=3:pred.append(y)
        return torch.stack(pred,1)


def curvature(g):
    v=torch.diff(g,dim=1);return 1-F.cosine_similarity(v[:,:-1],v[:,1:],dim=-1,eps=1.e-6).mean()


def guards(z,x):
    # Source-PCA reconstruction and variance/correlation protect appearance and scale.
    stable=z[...,:32]
    anchor=F.smooth_l1_loss(stable,x)
    g=z[:,:,0].reshape(-1,z.shape[-1]);g=g-g.mean(0)
    sd=(g.square().mean(0)+1.e-4).sqrt()
    cov=(g/sd).T@(g/sd)/len(g)
    return .1*anchor+.2*(.55-sd).relu().mean()+.03*(cov-torch.diag_embed(cov.diag())).square().mean()

