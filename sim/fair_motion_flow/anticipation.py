"""Predict a held plan's ordered sensory consequences and mix deviations before cutting."""
import torch
from torch import nn
from torch.nn import functional as F

from model import Attention, D, H, Expert


# Two views, sixteen spatial cells, three color channels and eight measured robot coordinates.
MEASURED = 2 * 16 * 3 + 8


class AnticipatingExpert(Expert):
    def __init__(self,mode,condition_actions=True):
        super().__init__(mode)
        self.condition_actions=condition_actions
        self.dynamics_input = nn.Linear(7,D)
        self.dynamics = nn.Sequential(Attention(causal=True),nn.LayerNorm(D),nn.Linear(D,MEASURED))
        self.sensory_change = nn.Sequential(nn.Linear(MEASURED,D),nn.SiLU(),nn.Linear(D,D))
        self.mixture = nn.Sequential(nn.Linear(2*D,D),nn.SiLU(),nn.Linear(D,D))

    def vision(self,pixels):
        tokens = super().vision(pixels)
        shape = pixels.shape[:-3]
        pooled = pixels.reshape(-1,4,16,4,16,3).float().mean((2,4)).reshape(*shape,16,3)/255.
        return torch.cat((tokens,pooled),-1)

    def history(self,vision,q,previous,text):
        x = super().history(vision[...,:D],q,previous,text)
        obs = torch.cat((vision[...,D:].flatten(-3),(q-self.q_mean)/self.q_sd),-1)
        return torch.cat((x,obs),-1)

    def velocity(self,noisy,t,h):
        return super().velocity(noisy,t,h[...,:D])

    def anticipate(self,launch,plan):
        # Row j predicts measured change after executing commands 0..j inclusive.
        normalized=(plan-self.a_mean)/self.a_sd
        u = self.dynamics_input(normalized if self.condition_actions else torch.zeros_like(normalized))
        return self.dynamics(u+self.action_position+launch[:,None,:D])

    def score(self,h,plan,age,launch):
        b = torch.arange(len(age), device=age.device)[:,None]
        obs = h[:,-3:,D:]
        ages = age[:,None] + torch.tensor([-4,-2,0],device=age.device)
        predicted = self.anticipate(launch,plan)
        delta = predicted[b,(ages-1).clamp(0,H-1)]
        error = (obs-launch[:,None,D:]-delta)*(ages>0)[...,None]
        raw = h[:,-3:,:D]
        discrepancy = self.sensory_change(error)
        corrected = raw+self.mixture(torch.cat((raw,discrepancy),-1))
        return super().score(corrected,plan,age)


def measure(bank,ids,model):
    # Ground-truth observations only. These indices are never passed to the deployed policy.
    px=bank.rgb[ids].reshape(*ids.shape,2,4,16,4,16,3).float().mean((-4,-2))
    visual=px.flatten(-4)/255.
    return torch.cat((visual,(bank.q[ids]-model.q_mean)/model.q_sd),-1)

