"""Run a terminal-return observer without changing the original motor's observation or action weights."""
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from model import ActorPolicy, DualActor, FIRST, LAST, HISTORY


class FrozenMotorClock:
    def __init__(self, motor_path, clock_path, device='cuda'):
        self.motor=ActorPolicy.load(motor_path,device)
        ck=torch.load(clock_path,map_location=device,weights_only=True)
        assert sha256(Path(motor_path).read_bytes()).hexdigest()==ck['action_motor_sha256']
        self.clock=DualActor(ck['mode']).to(device).eval()
        self.clock.load_state_dict(ck['clock_state'])
        self.device=device
        self.reset()

    def reset(self):
        self.motor.reset()
        self.inputs=deque(maxlen=HISTORY)
        self.selected=None

    @torch.inference_mode()
    def step(self,front,wrist,q,previous,language,tick,offer_age=None):
        """offer_age=None runs fixed ten. An integer prespecifies one chance to launch now versus 15."""
        if offer_age is not None:
            assert FIRST<=offer_age<LAST
        self.inputs.append(tuple(np.asarray(x).copy()for x in (front,wrist,q,previous)))
        phase=int(tick)%20
        if phase==0:self.selected=None
        score=None
        if phase==offer_age:
            seq=[self.inputs[0]]*(HISTORY-len(self.inputs))+list(self.inputs)
            history=tuple(torch.as_tensor(np.stack(v),device=self.device)[None] for v in zip(*seq))
            text=torch.as_tensor(language,device=self.device).reshape(1,512)
            score=float(self.clock.scores((*history,text),self.motor.held[None],torch.tensor([phase],device=self.device)))
            self.selected=phase if score>0 else LAST
        second=10 if offer_age is None else (self.selected if self.selected is not None else LAST)
        a,info=self.motor.step(front,wrist,q,previous,language,tick,force_second=second)
        info['utility']=score
        return a,info
