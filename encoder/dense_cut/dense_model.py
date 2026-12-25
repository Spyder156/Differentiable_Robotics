"""A causal stop distribution over every interior split in a twenty-tick block."""
import math
import torch
from torch import nn
from multichunk import Mixer

BLOCK=20
FIRST=5
LAST=15


class DenseModel(Mixer):
    def __init__(self):
        super().__init__()
        self.age_bias=nn.Parameter(torch.zeros(LAST-FIRST))
        self.center=nn.Parameter(torch.tensor(.40))

    def decision(self,score,phase):
        # Uniform default exit distribution conditional on surviving to each tick.
        return 10*(score-self.center)+self.age_bias[phase-FIRST]-math.log(LAST-phase)

    def hazards(self,score):
        phases=torch.arange(FIRST,LAST,device=score.device)
        return 10*(score[...,FIRST:LAST]-self.center)+self.age_bias-(LAST-phases).log()


def probabilities(logits):
    p=logits.sigmoid();survive=torch.cumprod(1-p,dim=-1)
    return torch.cat((p[...,:1],p[...,1:]*survive[...,:-1],survive[...,-1:]),-1)


def stopping_loss(values,costs):
    # At each feasible tick, compare committing to this split against the conditional
    # continuation cost under the current causal router. Future expert actions are labels only.
    p=values.sigmoid();curve=costs.detach();later=curve[:,-1];adv=[]
    with torch.no_grad():
        for j in reversed(range(LAST-FIRST)):
            adv.append(later-curve[:,j]);later=p[:,j]*curve[:,j]+(1-p[:,j])*later
        delta=torch.stack(adv[::-1],1);target=(delta/.022).sigmoid()
    dense=nn.functional.binary_cross_entropy_with_logits(values,target)
    expected=(probabilities(values)*costs).sum(1).mean()
    return expected+.13*dense,expected,dense


def choose(logits,threshold):
    # The last candidate is compulsory. This is causal even if scores are evaluated in batch.
    y=logits>=threshold;return torch.cat((y,torch.ones_like(y[:,:1])),1).float().argmax(1)+FIRST
