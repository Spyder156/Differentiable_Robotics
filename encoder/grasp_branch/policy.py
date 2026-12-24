"""Causal branch-value models for continuing or replacing a manipulation plan."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def temporal_difference(sequence):
    return torch.cat((torch.zeros_like(sequence[:, :1]), sequence[:, 1:] - sequence[:, :-1]), dim=1)


def robot_channels(proprio, previous_action):
    """All channels at t are observable before sending the next command."""
    aperture = (proprio[..., 6] - proprio[..., 7]).abs().unsqueeze(-1)
    state = torch.cat((proprio, aperture), dim=-1)
    return torch.cat((state, temporal_difference(state), state - state[:, :1], previous_action), dim=-1)


def geometric_turn(states, lengths):
    """Maximum supported turn in the last eight observations, averaged over two lags.

    The value is (1-cos(theta))/2. A stopped interval has no direction and
    contributes zero. The operator and its causal time windows are fixed.
    """
    t = torch.arange(states.shape[1], device=states.device)[None, :]
    turns = []
    for lag in (2, 4):
        indices = t[0]
        incoming = states[:, (indices-lag).clamp_min(0)] - states[:, (indices-2*lag).clamp_min(0)]
        outgoing = states - states[:, (indices-lag).clamp_min(0)]
        norm_product = incoming.norm(dim=-1) * outgoing.norm(dim=-1)
        dot = (incoming*outgoing).sum(dim=-1)
        direction_change = ((norm_product-dot) / (2*(norm_product+1e-6))).clamp(0,1)
        valid = (t >= 2*lag) & (t < lengths[:, None]) & (t >= lengths[:, None]-8)
        turns.append(direction_change.masked_fill(~valid, 0).amax(dim=1))
    return torch.stack(turns).mean(dim=0)


class BranchPolicy(nn.Module):
    def __init__(self, vision_dim, robot_dim, goals, method, sensors, hidden=48):
        super().__init__()
        self.method = method
        self.sensors = sensors
        self.vision_dim = vision_dim
        self.robot_dim = robot_dim
        # Current frame, displacement across available history, local visual velocity.
        input_dim = (3*vision_dim if sensors != 'proprio' else 0) + (robot_dim if sensors != 'vision' else 0)
        self.input = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.goal = nn.Embedding(goals, hidden)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.state = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        # The same contextual state must carry present state and predict future change.
        target_dim = (vision_dim if sensors != 'proprio' else 0) + (robot_dim if sensors != 'vision' else 0)
        self.read_current = nn.Linear(hidden, target_dim)
        self.read_delta = nn.Sequential(nn.Linear(hidden+7, hidden), nn.GELU(), nn.Linear(hidden, target_dim))
        if method == 'value':
            self.branch_values = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
        elif method == 'ranked':
            self.free_score = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, vision, robot, actions, lengths, goal_ids):
        input_parts, target_parts = [], []
        if self.sensors != 'proprio':
            input_parts.extend((vision, vision-vision[:, :1], temporal_difference(vision)))
            target_parts.append(vision)
        if self.sensors != 'vision':
            input_parts.append(robot)
            target_parts.append(robot)
        tokens = self.input(torch.cat(input_parts, -1)) + self.goal(goal_ids)[:, None]
        hidden, _ = self.temporal(tokens)
        h = self.state(hidden)
        end = h[torch.arange(len(h), device=h.device), lengths-1]
        target = torch.cat(target_parts, -1)
        time = torch.arange(h.shape[1], device=h.device)[None, :]
        valid = time < lengths[:, None]
        reconstruct = F.smooth_l1_loss(self.read_current(h)[valid], target[valid])
        # a_(t) generates observation t+1. Its use here is confined to the auxiliary training decoder.
        decoder_action = torch.zeros_like(actions[:, 1:]) if self.sensors == 'vision' else actions[:, 1:]
        transition = self.read_delta(torch.cat((h[:, :-1], decoder_action), -1))
        delta = target[:, 1:]-target[:, :-1]
        predict = F.smooth_l1_loss(transition[valid[:, 1:]], delta[valid[:, 1:]]) if valid[:, 1:].any() else reconstruct*0
        if self.method == 'value':
            logits = self.branch_values(end)
            values = logits.sigmoid()
            score = values[:, 1]-values[:, 0]
        elif self.method == 'ranked':
            logits = None
            score = self.free_score(end).squeeze(-1).sigmoid()
        else:
            logits = None
            score = geometric_turn(h, lengths)
        return score, logits, reconstruct+predict


def objective(model, batch, outcomes):
    score, logits, aux = model(**batch)
    advantage = outcomes[:, 1] - outcomes[:, 0]
    if model.method == 'value':
        # Learn Q(continue) and Q(replan) separately from both outcomes at the same physical state.
        decision = F.binary_cross_entropy_with_logits(logits, outcomes)
    elif model.method == 'detached':
        return aux
    else:
        # At a fixed global replan budget the ordering of paired payoff differences
        # determines value. Ties carry no ordering information.
        ordered = advantage[:, None] > advantage[None, :]
        margins = score[:, None]-score[None, :]
        decision = F.softplus(-8*margins[ordered]).mean() if ordered.any() else score.sum()*0
    return decision + .10*aux
