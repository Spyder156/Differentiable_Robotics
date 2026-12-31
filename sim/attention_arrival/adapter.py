"""Reread arrived observations to correct only the unexecuted part of a released action plan."""
import copy
import torch
from torch import nn

class Arrival(nn.Module):
    def __init__(self,parent,stale):
        super().__init__()
        self.stale=stale
        self.editor=copy.deepcopy(parent)
        self.executed=copy.deepcopy(parent.command)
        self.executed_pos=nn.Parameter(parent.slot[:4].detach().clone())
        nn.init.zeros_(self.editor.write.weight);nn.init.zeros_(self.editor.write.bias)

    def forward(self,launch_rgb,current_rgb,current_robot,goal,first_hidden,held,executed):
        frame=launch_rgb if self.stale else current_rgb
        ctx,_,_=self.editor.start(frame,current_robot,held,goal)
        ctx=torch.cat((ctx,self.executed(executed)+self.executed_pos),dim=1)
        h=first_hidden[:,4:]+self.editor.command(held[:,4:])
        h=h+self.editor.sense(self.editor.norms[0](h),ctx,ctx,need_weights=False)[0]
        y=self.editor.norms[1](h)
        h=h+self.editor.sequence(y,y,y,attn_mask=self.editor.causal[:6,:6],need_weights=False)[0]
        h=h+self.editor.ff(self.editor.norms[2](h))
        raw=self.editor.write(h)
        return torch.cat((.20*raw[...,:6].tanh(),raw[...,6:]),-1)

    @staticmethod
    def jaw_logit(held,delta,alpha):
        prior=torch.where(held[...,6]>=0,2.,-2.)
        return prior+alpha*delta[...,6]

    @classmethod
    def apply(cls,held,delta,alpha):
        logits=cls.jaw_logit(held,delta,alpha)
        keep=(logits>=0)==(held[...,6]>=0)
        jaw=torch.where(keep,held[...,6],torch.where(logits>=0,1.,-1.))
        return torch.cat((held[...,:6]+alpha*delta[...,:6],jaw[...,None]),-1)

    @torch.inference_mode()
    def correct(self,launch_rgb,arrival_rgb,current_robot,goal,cache,held,applied,alpha):
        device=self.executed.weight.device
        def tensor(x):
            return torch.as_tensor(x,device=device)[None]
        goal=self.editor.goal_table[goal:goal+1]
        cmd=tensor(held).float()
        delta=self(tensor(launch_rgb),tensor(arrival_rgb),tensor(current_robot).float(),goal,cache["h"],cmd,tensor(applied).float())
        result=cmd[0].clone();result[4:]=self.apply(cmd[:,4:],delta,alpha)[0]
        return result.cpu().numpy()
