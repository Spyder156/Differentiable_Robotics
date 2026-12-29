"""Two visual streams, a bounded causal mixer, an ordered motor and a two-query clock."""
import math
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WIDTH = 96
WINDOW = 8
HISTORY = 12
HORIZON = 20
FIRST, LAST = 5, 15


class DualActor(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("fixed", "turn", "direct")
        self.mode = mode
        for field, size in (("front", 32), ("wrist", 32), ("q", 8), ("a", 7)):
            self.register_buffer(field + "_mean", torch.zeros(size))
            self.register_buffer(field + "_sd", torch.ones(size))
        self.visual = nn.ModuleList(nn.Linear(32, 48) for _ in range(2))
        self.position = nn.Parameter(torch.randn(2, 17, 48) * .02)
        self.context = nn.Sequential(nn.Linear(512 + 15, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.camera_query = nn.Linear(WIDTH, 2 * 48)
        self.fusion = nn.Sequential(nn.Linear(WIDTH + 96, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.relative = nn.Parameter(torch.linspace(-1., 0., WINDOW))
        self.history_norm = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))
        self.state_norm = nn.LayerNorm(WIDTH)
        self.motor = nn.Sequential(nn.Linear(WIDTH, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 20 * 7))
        # Every arm includes the same trainable tensors. Gates share the entire trunk and plan reader.
        self.plan = nn.Sequential(nn.Linear(20 * 8 + 2, 64), nn.SiLU(), nn.Linear(64, WIDTH))
        self.path = nn.Sequential(nn.Linear(WIDTH * 2, 128), nn.SiLU(), nn.Linear(128, WIDTH))
        self.direction = nn.Linear(WIDTH, WIDTH)
        self.offset = nn.Parameter(torch.tensor(-.5))

    def norm(self, name, x):
        return ((x.float() - getattr(self, name + "_mean")) / getattr(self, name + "_sd")).clamp(-10, 10)

    def encode(self, front, wrist, q, previous, language):
        batch, length = q.shape[:2]
        text = language[:, None].expand(-1, length, -1)
        context = self.context(torch.cat((text, self.norm("q", q), self.norm("a", previous)), -1))
        queries = self.camera_query(context).reshape(batch, length, 2, 48)
        views = []
        for i, (name, frame) in enumerate((("front", front), ("wrist", wrist))):
            cells = self.visual[i](self.norm(name, frame)) + self.position[i]
            weights = (cells * queries[:, :, i, None]).sum(-1).div(math.sqrt(48)).softmax(-1)
            views.append((cells * weights[..., None]).sum(-2))
        state = self.fusion(torch.cat([context, *views], -1))
        query, key, value = self.qkv(state).chunk(3, -1)
        rel = torch.arange(length, device=state.device)[:, None] + torch.arange(1-WINDOW, 1, device=state.device)
        rel = rel.clamp_min(0)
        scores = (query[:, :, None] * key[:, rel]).sum(-1) / math.sqrt(WIDTH)
        pooled = ((scores + self.relative).softmax(-1)[..., None] * value[:, rel]).sum(-2)
        hidden = self.history_norm(state + pooled)
        return self.state_norm(hidden + self.ff(hidden))

    def forecasts(self, h):
        return self.motor(h).reshape(*h.shape[:-1], HORIZON, 7)

    def native(self, pred):
        continuous = pred[..., :6].float() * self.a_sd[:6] + self.a_mean[:6]
        jaw = torch.where(pred[..., 6:] >= 0, 1., -1.)
        return torch.cat((continuous.clamp(-1, 1), jaw), -1)

    def logit(self, h, anchor, stage, plan):
        """h[B,T,96]; anchor[B,S] indexes latest observed tick; stage[B,S] is plan age."""
        b = torch.arange(h.shape[0], device=h.device)[:, None]
        stages = torch.stack((stage-4,stage-2,stage), -1).clamp_min(0)
        indices = torch.stack((anchor-4,anchor-2,anchor), -1).clamp_min(0)
        commands = torch.arange(HORIZON, device=h.device)
        # Ordered proposals below age are consumed. The remaining ordered forecast includes the commands that might later be superseded.
        mask = commands[None,None,None,:] >= stages[..., None]
        remaining = self.norm("a", plan)[:,None,None].expand(-1,stage.shape[1],3,-1,-1) * mask[..., None]
        active = torch.cat((remaining,mask[...,None].to(remaining.dtype)), -1).flatten(-2)
        age = stages.float() / HORIZON
        plan_context = self.plan(torch.cat((active,age[...,None],(1-age)[...,None]),-1))
        local = h[b[...,None],indices]
        surface = local + self.path(torch.cat((local, plan_context), -1))
        reference = F.normalize(self.direction(plan_context[:,:,-1] + .5*(surface[:,:,0] + surface[:,:,1])).float(), dim=-1)
        if self.mode == "turn":
            a = F.normalize((surface[:,:,1]-surface[:,:,0]).float(), dim=-1, eps=1.e-5)
            c = F.normalize((surface[:,:,2]-surface[:,:,1]).float(), dim=-1, eps=1.e-5)
            signal = c-a
        else:
            signal = F.normalize(surface[:,:,-1].float(), dim=-1, eps=1.e-5)
        return math.sqrt(WIDTH) * (reference * signal).sum(-1) + self.offset

    def scores(self, history, plan, age):
        """Differentiable source fork API. history=(front,wrist,q,prev,language) ordered oldest first."""
        h = self.encode(*history)
        age = torch.as_tensor(age, device=h.device).reshape(-1,1)
        return self.logit(h, torch.full_like(age,h.shape[1]-1), age, plan).squeeze(1)


class ActorPolicy:
    def __init__(self, model, device):
        self.model = model.eval()
        self.device = device
        self.reset()

    @classmethod
    def load(cls, path, device="cuda"):
        ck = torch.load(path, map_location=device, weights_only=True)
        model = DualActor(ck["mode"]).to(device)
        model.load_state_dict(ck["state"])
        return cls(model, device)

    def reset(self):
        self.observed = deque(maxlen=HISTORY)
        self.held = None
        self.second = False
        self.last = None

    @torch.inference_mode()
    def step(self, front, wrist, q, prev, language, tick, force_second=None):
        t = int(tick)
        assert self.last is None and t == 0 or self.last == t-1
        if force_second is not None:
            assert FIRST <= int(force_second) <= LAST
        self.last = t
        self.observed.append(tuple(np.asarray(x).copy() for x in (front, wrist, q, prev)))
        obs = [self.observed[0]] * (HISTORY-len(self.observed)) + list(self.observed)
        arrays = [torch.as_tensor(np.stack(v),device=self.device)[None] for v in zip(*obs)]
        lang = torch.as_tensor(np.asarray(language),device=self.device).reshape(1,512)
        h = self.model.encode(*arrays,lang)
        phase = t % HORIZON
        if phase == 0:
            self.second = False
        utility = None
        launch = phase == 0
        if FIRST <= phase <= LAST and not self.second:
            anchor = torch.tensor([[HISTORY-1]],device=self.device)
            prior = self.held[None]
            score = self.model.logit(h,anchor,torch.full_like(anchor,phase),prior)
            utility = float(score)
            launch = phase == force_second if force_second is not None else (
                phase == 10 if self.model.mode == "fixed" else utility > 0 or phase == LAST)
            if launch:
                self.second = True
        if launch:
            self.held = self.model.native(self.model.forecasts(h[:,-1]))[0]
            self.launch_tick = t
        age = t-self.launch_tick
        return self.held[age].cpu().numpy().copy(), dict(start=bool(launch), age=age, utility=utility,
            phase=phase, plan=self.held.cpu().numpy().copy(), proposal=self.held.cpu().numpy().copy(), state=h[0,-1].float().cpu().numpy())
