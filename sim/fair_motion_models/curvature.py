"""An immutable full-space turning-angle rule applied to the learned goal/plan-conditioned path."""
import torch
import torch.nn.functional as F
from model import PixelActor,PixelPolicy,HORIZON

KINDS=('magnitude','magnitude_stop')


class CurvatureActor(PixelActor):
    def __init__(self,kind):
        assert kind in KINDS
        super().__init__('turn');self.kind=kind

    def logit(self,h,anchor,stage,plan):
        b=torch.arange(h.shape[0],device=h.device)[:,None]
        lag=torch.tensor([4,2,0],device=h.device)
        ages=(stage[...,None]-lag).clamp_min(0)
        indices=((anchor-stage)[...,None]+ages).clamp_min(0)
        keep=torch.arange(HORIZON,device=h.device)>=ages[...,None]
        commands=self.norm('a',plan)[:,None,None]*keep[...,None]
        order=torch.cat((commands,keep[...,None]),-1).flatten(-2)
        clock=ages.float()/HORIZON
        context=self.plan(torch.cat((order,clock[...,None],(1-clock)[...,None]),-1))
        state=h[b[...,None],indices];path=state+self.path(torch.cat((state,context),-1))
        v0=F.normalize((path[:,:,1]-path[:,:,0]).float(),dim=-1,eps=1e-5)
        v1=F.normalize((path[:,:,2]-path[:,:,1]).float(),dim=-1,eps=1e-5)
        # A true stationary span has no defined tangent. A change from a pause should have
        # magnitude zero for this angle-only rule. The same mask applies in both arms.
        valid=((path[:,:,1]-path[:,:,0]).float().norm(dim=-1)>1e-5)&((path[:,:,2]-path[:,:,1]).float().norm(dim=-1)>1e-5)
        magnitude=torch.linalg.vector_norm(v1-v0,dim=-1)*valid.float()
        score=6*(magnitude-1)
        return score.detach() if self.kind=='magnitude_stop' else score


class CurvaturePolicy(PixelPolicy):
    @classmethod
    def load(cls,path,device='cuda'):
        ck=torch.load(path,map_location=device,weights_only=True)
        m=CurvatureActor(ck['mode']).to(device);m.load_state_dict(ck['state']);return cls(m,device)
