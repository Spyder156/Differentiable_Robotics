"""A chunk can issue a latent feedback policy that remains active for several ticks."""
import torch
from torch import nn
from torch.nn import functional as F

from model import CONTEXT,MAX,TICKS,Segmental


class OptionPolicy(Segmental):
    def __init__(self, encoder, language):
        super().__init__(encoder,language)
        del self.motor
        self.option=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,32))
        self.phase=nn.Embedding(MAX,12)
        self.feedback=nn.Sequential(nn.Linear(96+8,32),nn.LayerNorm(32),nn.GELU())
        self.control=nn.Sequential(nn.LayerNorm(32+12+32),nn.Linear(76,144),nn.GELU(),nn.Linear(144,7))
        self.plane=nn.Linear(128,8)
        self.plane_weights=nn.Parameter(torch.zeros(4))

    def hazard(self,h,kind):
        xy=self.plane(h)
        if kind=='signed':
            v=F.normalize((xy[:,1:]-xy[:,:-1]).unflatten(-1,(4,2)),dim=-1,eps=1e-4)
            a,b=v[:,:-1],v[:,1:]
            turn=(a[...,0]*b[...,1]-a[...,1]*b[...,0])@self.plane_weights.softmax(0)
            s=F.pad(turn,(2,0))
        else:
            s=xy.mean(-1).tanh()
        return self.bias+self.gain*s

    def emit(self,option,age,change):
        return self.control(torch.cat([option,self.phase(age),self.feedback(change)],-1))

    def sequence(self,x,q,previous,language,kind,use_feedback):
        z=self.encoder(x)
        view=self.view(z.flatten(-2))
        goal=self.goal(language)[:,None].expand(-1,view.size(1),-1)
        h=self.mix(torch.cat([view,q,previous,goal],-1))[0]
        s=torch.cat([view,q],-1)[:,CONTEXT:]
        age=torch.arange(MAX,device=x.device)
        tick=torch.arange(TICKS,device=x.device)[:,None]+age[None]
        changes=s[:,tick.clamp(max=TICKS-1)]-s[:,:,None]
        if not use_feedback:changes=torch.zeros_like(changes)
        token=self.option(h[:,CONTEXT:])
        shape=changes.shape[:-1]
        motor=self.emit(token[:,:,None].expand(*shape,32),age.expand(shape),changes)
        return motor,self.hazard(h,kind)[:,CONTEXT:],token


def specification():
    return dict(steps=9000,seeds=[11,22,33],arms=['fixed_live','direct_live','signed_live','signed_open'],
        training='Every arm starts with the same seed-matched trained fixed-eight visual encoder and causal multimodal mixer. The original sequence decoder is discarded. The high-level token, action head, geometric projection and gate start fresh. All views, robot states, action history, 489 feasible causal partitions, step count and minibatches are matched.',
        motor='The 32-value chunk token is issued at a boundary. The low-level motor combines it with its age and the change in current visual and joint signals since issuance. Goal language reaches the motor only through that token. The open-loop arm trains on zero within-chunk change. Architecture, feedback network and observation cadence are otherwise shared. All arms process images each tick; high-level queries and motor control ticks are different units.',
        loss='Exact expected per-tick imitation error under the legal causal boundary distribution on the recorded expert trajectory. Commands at time t can use feedback through t only. The high-level token is fixed from issuance. No segment annotation, human recovery rule, cross-episode alignment loss or test outcomes enter fitting.',
        native='All 16 new starts crossed with three independently fitted seeds. Four high-level tokens per full block of 32 native controls. Within the signed arm compare learned vs fixed using identical motor weights, fresh vs frozen feedback, and ablating the token at the action head. Compare live vs separately trained open-loop skills and an equally trained direct reader. Report familiar and long-task outcomes separately, task-cluster paired intervals.',
        inference='Median stopping time, min four max twelve ticks, with legal end-of-block constraints. Fixed-eight uses the same number of issues. At block start four most recent observed sensor tokens prime the causal mixer. Prior to episode start duplicate the first valid observation.',
        cases=[dict(suite=s,task=t,init=i) for i in (6,41) for s in ('spatial','object','goal','10') for t in (1,5)],
        deployment={'signed_live':['learned','fixed','stale','zero_token'],'direct_live':['learned','fixed'],'fixed_live':['fixed','stale'],'signed_open':['learned','fixed']})
