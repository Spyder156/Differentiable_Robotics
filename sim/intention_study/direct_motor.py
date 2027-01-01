"""Compute an actual seven-coordinate action from an intention and observed state.

No previously forecast action is read or added in direct(). The parent initializes
this readout slot-by-slot; its entire action path remains trainable afterwards.
"""
import math
import torch
from torch import nn
from model import D,HORIZON,IntentMotor,Policy

class DirectMotor(IntentMotor):
    def __init__(self,kind):
        super().__init__(kind)
        self.tok=nn.Linear(D,192)
        self.obs=nn.Linear(D,192,bias=False)
        self.age=nn.Embedding(HORIZON,192)
        self.norm=nn.LayerNorm(192)
        self.slot_weight=nn.Parameter(torch.zeros(HORIZON,7,192))
        self.slot_bias=nn.Parameter(torch.zeros(HORIZON,7))
        for m in (self.token_feedback,self.observed_feedback,self.phase,self.feedback_read,self.parent.motor):m.requires_grad_(False)

    @classmethod
    def from_parent(cls,path,kind='intention'):
        m=super().from_parent(path,kind)
        first,norm,_,final=m.parent.motor
        with torch.no_grad():
            m.tok.load_state_dict(first.state_dict());m.norm.load_state_dict(norm.state_dict())
            m.obs.weight.zero_();m.age.weight.zero_()
            m.slot_weight.copy_(final.weight.view(HORIZON,7,192));m.slot_bias.copy_(final.bias.view(HORIZON,7))
        return m

    def direct(self,token,state,age):
        age=torch.as_tensor(age,device=token.device,dtype=torch.long)
        if int(age.min())<0 or int(age.max())>=HORIZON:raise ValueError('Invalid control age')
        v=torch.nn.functional.silu(self.norm(self.tok(token)+self.obs(state)+self.age(age)))
        # Age is fixed at each slot and selects the learned command map for that slot.
        return torch.einsum('...h,...ah->...a',v,self.slot_weight[age])+self.slot_bias[age]

    def open(self,z):
        token=self.issue_token(z)
        return token,self.direct(token[...,None,:],z[...,None,:],torch.arange(HORIZON,device=z.device))

    def proposal_from_token(self,token):
        return self.direct(token[...,None,:],token[...,None,:],torch.arange(HORIZON,device=token.device))

    def execute(self,token,hnow,age,proposal=None,kind=None):
        return self.direct(token,hnow,age)

class DirectPolicy(Policy):
    @classmethod
    def load(cls,path,device='cuda',kind=None,schedule='fixed'):
        ck=torch.load(path,weights_only=True,map_location='cpu')
        kind=ck['kind'] if kind is None else kind
        if kind!=ck['kind']:raise ValueError('Each direct readout has its own fitted weights')
        m=DirectMotor(kind);m.load_state_dict(ck['state'])
        return cls(m.to(device),device,schedule)
    def execution_state(self,observed):
        return self.opening_observed if self.model.kind=='command' else observed
