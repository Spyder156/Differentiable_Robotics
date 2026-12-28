"""Marginalize complete, causally chosen segmentations with no periodic chunk boundaries."""
import torch
from torch.nn import functional as F

MIN_AGE=2
MAX_AGE=10
WARMUP=10
LENGTH=22
NAMES=('fixed','direct','turn','integral')
def hazard(logit,bend,t,age,rule,bias,gain):
    if age<MIN_AGE:return torch.zeros_like(logit[:,t])
    if age==MAX_AGE:return torch.ones_like(logit[:,t])
    if rule=='fixed':return torch.full_like(logit[:,t],float(age==6))
    if rule=='integral':
        # Integrated absolute angular change over the path since the last issue.
        measured=bend[:,t-age+1:t+1].sum(1)
        return (bias+F.softplus(gain)*(measured-2.)).sigmoid()
    return logit[:,t].sigmoid()

def marginal(cost,logit,bend,rule,bias,gain,warm=WARMUP,fixed_interval=6):
    # The distribution at the previous tick has ages 0..9. At a candidate
    # decision those same plans have ages 1..10, with the last forced to refresh.
    max_age=cost.shape[-1]
    batch,n=logit.shape;device=logit.device
    one=torch.ones_like(logit[:,0]);ages=torch.arange(1,max_age+1,device=device)
    ticks=torch.arange(n,device=device)
    if rule=='integral':
        running=F.pad(bend.cumsum(1),(1,0))
        start=(ticks[:,None]+1-ages).clamp_min(0)
        values=running[:,1:,None]-running[:,start]
        p=(bias+F.softplus(gain)*(values-2.)).sigmoid()
    elif rule=='fixed':
        p=(ages==fixed_interval).to(logit.dtype)[None,None].expand(batch,n,-1)
    else:p=logit.sigmoid()[:,:,None].expand(-1,-1,max_age)
    p=torch.where(ages<MIN_AGE,0.,torch.where(ages==max_age,1.,p))
    current=ages-1;launch=(ticks[:,None]-current).clamp_min(0)
    error=cost[:,launch,current.expand(n,-1)]
    w=F.pad(one[:,None],(0,max_age-1))
    losses=[error[:,0,0]];launches=[one];hist=[]
    for t in range(1,n):
        mass=w*p[:,t];new=mass.sum(1);hist.append(mass)
        w=torch.cat([new[:,None],w[:,:-1]*(1-p[:,t,:-1])],1)
        losses.append((w*error[:,t]).sum(1));launches.append(new)
    return (torch.stack(losses,1)[:,warm:].mean(),torch.stack(launches,1)[:,warm:].mean(),
            torch.stack(hist,1)[:,max(0,warm-1):].sum((0,1)),w.sum(1))

def check():
    import itertools
    torch.manual_seed(42);n=7
    logit=torch.randn(1,n,requires_grad=True);b=torch.rand(1,n)
    cost=torch.rand(1,n,MAX_AGE,requires_grad=True)
    v,q,_,mass=marginal(cost,logit,b,'direct',torch.tensor(0.),torch.tensor(1.),warm=0)
    leaf=[]
    def visit(t,last,p,total,count):
        if t==n:leaf.append((p,total,count));return
        age=t-last;cut=float(logit[0,t].detach().sigmoid()) if age>=MIN_AGE else 0
        if cut:visit(t+1,t,p*cut,total+float(cost[0,t,0].detach()),count+1)
        visit(t+1,last,p*(1-cut),total+float(cost[0,last,age].detach()),count)
    visit(1,0,1.,float(cost[0,0,0].detach()),1)
    assert abs(sum(p*l/n for p,l,_ in leaf)-v.item())<1e-6
    assert abs(sum(p*k/n for p,_,k in leaf)-q.item())<1e-6
    assert torch.allclose(mass,torch.ones_like(mass))
    v.backward();assert logit.grad.abs().sum()>0 and cost.grad.abs().sum()>0
    print('Marginal ordered loss and query rate match exhaustive enumeration of all legal segmentations.')
if __name__=='__main__':check()
