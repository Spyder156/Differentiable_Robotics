"""Full-space turning at a fixed distance along the observed latent polyline."""
import math
import torch
from torch.nn import functional as F

def support(z,time,radius):
    # Indexing the interpolation interval is piecewise constant. Its endpoints and
    # interpolation weights remain differentiable inside each interval.
    recent=z.flip(1)
    dt=time.flip(1)[:,:-1]-time.flip(1)[:,1:]
    lengths=(recent[:,1:]-recent[:,:-1]).float().norm(dim=-1)/math.sqrt(z.shape[-1])
    lengths=lengths*(dt>0)
    dist=F.pad(lengths.cumsum(1),(1,0)).contiguous()
    half=torch.minimum(torch.as_tensor(radius,device=z.device),dist[:,-1]/2)
    levels=torch.stack([half,2*half],1)
    right=torch.searchsorted(dist,levels.contiguous(),right=False).clamp(1,z.shape[1]-1)
    left=right-1
    batch=torch.arange(len(z),device=z.device)[:,None]
    lo=dist[batch,left];hi=dist[batch,right]
    fraction=((levels-lo)/(hi-lo).clamp_min(1e-8)).clamp(0,1)
    interp=recent[batch,left]+fraction[:,:,None]*(recent[batch,right]-recent[batch,left])
    arrive=interp[:,0]-interp[:,1];depart=recent[:,0]-interp[:,0]
    valid=(half>1e-6)&(arrive.norm(dim=-1)>1e-6)&(depart.norm(dim=-1)>1e-6)
    change=(F.normalize(depart,dim=-1,eps=1e-6)-F.normalize(arrive,dim=-1,eps=1e-6))*valid[:,None]
    return change,.5*change.norm(dim=-1),half

def check():
    torch.manual_seed(7);dtype=torch.float64
    dims=2304;basis=torch.linalg.qr(torch.randn(dims,2,dtype=dtype))[0].T*math.sqrt(dims)
    # Same circular path and endpoint at four sampling cadences in an arbitrary orientation.
    rows=[]
    for stride in (1,2,4,8):
        t=torch.arange(0,241,stride,dtype=dtype)[None]/120
        arc=torch.stack([t.cos(),t.sin()],-1)@basis
        z=arc.requires_grad_(True);c,b,r=support(z,t,.24)
        _,_,v=support(torch.cat([t[...,None],t[...,None]*3],-1),t,.24)
        b.sum().backward();assert z.grad.isfinite().all()
        raw=.5*(F.normalize(z[:,-1]-z[:,-2],dim=-1)-F.normalize(z[:,-2]-z[:,-3],dim=-1)).norm()
        rows.append([float(raw.detach()),float(b.detach())])
    assert max(v[1] for v in rows)-min(v[1] for v in rows)<.004
    assert rows[-1][0]>7*rows[0][0]
    print('sampling strides 1,2,4,8; one-frame and equal-distance turns',rows)
if __name__=='__main__':check()
