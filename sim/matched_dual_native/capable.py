"""Use an imitation clock on the actual queued proposal of a frozen, capable ACT motor."""
from collections import deque
import numpy as np
import torch

from model import FIRST, LAST, HISTORY, HORIZON
from native import Controller


class CapablePolicy:
    def __init__(self, gate, motor):
        self.gate, self.motor = gate.eval(), motor.eval()
        self.device = next(self.gate.parameters()).device
        self.observed = deque(maxlen=HISTORY)
        self.ctrl = None
        self.launch_tick = None
        self.last = None
        self.held = None

    @torch.inference_mode()
    def step(self, front, wrist, q, previous, language, tick, force_second=None):
        assert force_second is None
        assert tick == (0 if self.last is None else self.last+1)
        self.last = tick
        goal = torch.as_tensor(language, device=self.device, dtype=torch.float32).reshape(1,-1)
        if self.ctrl is None:
            self.ctrl = Controller(self.motor, goal)
        visual = np.concatenate((front, wrist), axis=-1).reshape(1088)
        self.ctrl.hist.append((visual, q.copy(), previous.copy(), tick))
        self.observed.append((front, wrist, q.copy(), previous.copy()))
        history = [self.observed[0]]*(HISTORY-len(self.observed)) + list(self.observed)
        buffers = [torch.as_tensor(np.stack(x), device=self.device)[None] for x in zip(*history)]
        h = self.gate.encode(*buffers, goal)
        phase = tick % HORIZON
        if phase == 0:
            self.second = False
        launch = phase == 0
        score = None
        if FIRST <= phase <= LAST and not self.second:
            anchor = torch.tensor([[HISTORY-1]], device=self.device)
            level = self.gate.logit(h, anchor, torch.full_like(anchor, phase), self.held[None])
            score = float(level)
            launch = (phase==10 if self.gate.mode=="fixed" else score>0 or phase==LAST)
            self.second = launch
        if launch:
            # Exactly one genuine proposal per registered launch. The gate never decodes a substitute plan.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory = self.motor.mix(*self.ctrl.batch())
                proposal = self.motor.plan(memory)[0].float()
            self.held = self.motor.native(proposal)[0]
            self.launch_tick = tick
        age = tick-self.launch_tick
        assert 0 <= age < HORIZON
        actual_plan = self.held.cpu().numpy().copy()
        return actual_plan[age].copy(), dict(start=launch, age=age, utility=score, phase=phase,
                proposal=actual_plan, state=h[0,-1].float().cpu().numpy())
