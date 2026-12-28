"""Causal motor memory with unique physical observations and full-dimensional turn readouts."""
import torch
from torch import nn
from torch.nn import functional as F
from joint import JointActor

MODES=("physical_fixed","physical_direct","physical_turn","emitted_turn","elapsed_turn","ordinal_seconds_turn")
H=8

def unique_suffix(seconds,count):
    """Right-aligned indices for the last count distinct timestamps, aliases gather the first exact observation."""
    b,n=seconds.shape
    first=torch.ones_like(seconds,dtype=torch.bool)
    first[:,1:]=seconds[:,1:]!=seconds[:,:-1]
    ids=torch.arange(n,device=seconds.device).expand(b,n).masked_fill(~first,-1)
    if n<count:ids=F.pad(ids,(count-n,0),value=-1)
    ix=ids.sort(1).values[:,-count:]
    mask=ix<0
    return ix.clamp_min(0),mask

def gather(arr,idx):
    return arr[torch.arange(len(arr),device=arr.device)[:,None],idx]

def physical_bend(path,seconds):
    """Duplicating time does not add a tangent. A stationary segment has zero turning evidence."""
    ix,pad=unique_suffix(seconds,3)
    z=gather(path.float(),ix)
    a,b=z[:,1]-z[:,0],z[:,2]-z[:,1]
    na=a.norm(dim=-1);nb=b.norm(dim=-1)
    ok=~pad.any(-1)&(na>1e-4)&(nb>1e-4)
    vec=b/nb.clamp_min(1e-4)[:,None]-a/na.clamp_min(1e-4)[:,None]
    bend=.5*vec.norm(dim=-1)
    return torch.where(ok,bend,torch.zeros_like(bend)),ok

def interp(table,x):
    x=x.clamp(0,len(table)-1);lo=x.floor().long()
    a=x-lo
    return table[lo]*(1-a[...,None])+table[(lo+1).clamp_max(len(table)-1)]*a[...,None]

class PhysicalActor(JointActor):
    def __init__(self,variant):
        method={"physical_fixed":"fixed","physical_direct":"direct"}.get(variant,"turn")
        super().__init__(method,demo_hz=10.)
        self.variant=variant

    def context_at(self,z,q,prev,sec,lang):
        ordinal=self.variant=="ordinal_seconds_turn"
        ablation=self.variant=="elapsed_turn"
        xn=(z-self.vm)/self.vs;qn=(q-self.qm)/self.qs
        # The ablations retain the original sensory extractor, including absolute time and finite step.
        if ordinal or ablation:
            x=self.visual(xn,qn,prev,sec*10.,lang)
            lag=(sec-sec[:,-1:])*10+(H-1)
            pos=self.pos[:x.shape[1]] if ordinal else interp(self.pos,lag)
            h=self.context(x+pos)
            enriched=xn+self.expand(h);mem=self.integrate(h+self.gather(enriched))
            return mem,enriched,torch.zeros_like(sec,dtype=torch.bool)
        ix,pad=unique_suffix(sec,H)
        zn,qn,prev,t=gather(xn,ix),gather(qn,ix),gather(prev,ix),gather(sec,ix)
        base=self.visual(zn,qn,prev,torch.zeros_like(t),lang)
        # The motor can distinguish a held command that achieved no movement over 50 vs 500 ms.
        # It receives seconds, elapsed intervals, and the previously APPLIED command integrated over that interval.
        # Reuse the same sensor projector; these timing/command features do not manufacture geometric turns.
        dt=torch.diff(t,dim=1,prepend=t[:,:1]).clamp_min(0)
        timed=self.visual(zn,qn,prev*(dt*10)[...,None],t*10,lang)
        x=base
        age=(t[:,-1:]-t).clamp_min(0)
        # Time can modulate an observed change; passing time alone cannot synthesize a path.
        dx=torch.diff(x,dim=1,prepend=x[:,:1])
        x=x+dx*interp(self.pos,H-1-age*10)
        h=self.context(x,src_key_padding_mask=pad)
        # Padded queries are exact copies of the sole initial observation representation.
        first=(~pad).long().argmax(1)
        h=torch.where(pad[:,:,None],h[torch.arange(len(h),device=h.device),first][:,None],h)
        e=zn+self.expand(h);m=self.integrate(h+self.gather(e)+(timed-base))
        return m,e,pad

    def encode(self,z,q,u,sec,lang,clock_view=None):
        if clock_view=="emitted" or (clock_view is None and self.variant=="emitted_turn"):
            ix,support=unique_suffix(sec,H+2)
            Z,Q,U,T=gather(z,ix),gather(q,ix),gather(u,ix),gather(sec,ix)
            windows=lambda x:torch.stack([x[:,j:j+H] for j in range(3)],1).flatten(0,1)
            b=len(z)
            mem,path,pad=self.context_at(windows(Z),windows(Q),windows(U),windows(T),lang.repeat_interleave(3,0))
            m=mem.reshape(b,3,H,-1)[:,-1];p=path.reshape(b,3,H,-1);mask=pad.reshape(b,3,H)[:,-1]
            bend,valid=physical_bend(p[:,:,-1],T[:,-3:])
            return m,p[:,-1],mask,bend,valid
        if self.variant.startswith("physical") or self.variant=="emitted_turn":
            # Recover the last eight distinct samples even when an interior timestamp was repeated.
            ix,_=unique_suffix(sec,H)
            z,q,u,sec=(gather(f,ix) for f in (z,q,u,sec))
        else:z,q,u,sec=(f[:,-H:] for f in (z,q,u,sec))
        m,e,pad=self.context_at(z,q,u,sec,lang)
        if self.variant in ("ordinal_seconds_turn","elapsed_turn"):
            a=F.normalize((e[:,-2]-e[:,-3]).float(),dim=-1,eps=1e-5)
            b=F.normalize((e[:,-1]-e[:,-2]).float(),dim=-1,eps=1e-5)
            bend=.5*(b-a).norm(dim=-1);valid=torch.ones_like(bend,dtype=torch.bool)
        else:bend,valid=physical_bend(e,sec)
        return m,e,pad,bend,valid

    def clock(self,m,bend,valid):
        if self.method=="direct":
            logit=self.boundary(torch.cat([m[:,-1],m[:,-1]-m[:,-2]],-1)).flatten()
        else:logit=self.cut_bias+F.softplus(self.cut_gain)*(bend-.5)
        return torch.where(valid,logit,logit.new_full((),-30.))

    def decode(self,m,pad):
        b=len(m);latent=self.latent(m.new_zeros(b,32))[:,None]
        return self.action(self.decoder(self.query.expand(b,-1,-1),torch.cat([m,latent],1),memory_key_padding_mask=F.pad(pad,(0,1),value=False)))
