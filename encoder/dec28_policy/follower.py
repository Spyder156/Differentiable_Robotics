"""Predict a physical state trajectory and invert the error to a live three-step target."""
import torch
from torch import nn
from policy import Actor


class Follower(Actor):
    def __init__(self):
        super().__init__()
        self.inverse=nn.Sequential(nn.Linear(24,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,6))

    def control(self,goal_q,current,last,grip,zero=False):
        displacement=(goal_q-current)/self.qs
        if zero:displacement=torch.zeros_like(displacement)
        inputs=torch.cat([displacement,(current-last)/self.qs,(current-self.qm)/self.qs],-1)
        return torch.cat([self.inverse(inputs),grip[...,None]],-1)
