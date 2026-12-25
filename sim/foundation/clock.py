"""Frozen LIBERO mixer readout with a horizon-compatible, budget-matched clock."""
import numpy as np
import torch


class FrozenReadout:
    def __init__(self, checkpoint):
        from multichunk import Mixer
        ck = torch.load(checkpoint, weights_only=True, map_location='cpu')
        self.model = Mixer().cuda().eval()
        self.model.load_state_dict(ck['model'])
        self.mode = ck['mode']
        self.threshold = float(ck['threshold'])
        self.reset()

    def reset(self):
        self.previous_q = self.hidden = None
        self.local = []

    @torch.inference_mode()
    def score(self, z, q, previous):
        q = torch.as_tensor(q, device=z.device, dtype=torch.float32).reshape(1, 1, 8)
        previous = torch.as_tensor(previous, device=z.device, dtype=torch.float32).reshape(1, 1, 7)
        old = q if self.previous_q is None else self.previous_q
        hidden, self.hidden = self.model.sequence(z.reshape(1, 1, -1), q, previous, old, self.hidden)
        self.previous_q = q
        self.local = (self.local + [hidden[0, 0]])[-9:]
        return float(self.model.scores(torch.stack(self.local)[None], self.mode)[0, -1])


class Clock:
    def __init__(self, arm, threshold=0.):
        self.arm, self.threshold = arm, threshold
        self.last = 0
        self.chunks = 0
        self.last_sign = None
        self.event = False

    def tick(self, t, previous, score=np.nan):
        age = t - self.last
        sign = float(previous[6]) > 0
        if t > 1 and self.last_sign != sign:
            self.event = True
        self.last_sign = sign
        if self.arm in ('fixed10', 'fixed8'):
            cut = t % int(self.arm[5:]) == 0
        else:
            phase = t % 32
            if phase == 0:
                self.chunks = 0
                cut = True
            else:
                remaining = 4 - self.chunks
                can_cut = remaining > 0 and age >= 5 and phase >= 32 - 10 * remaining
                force = age >= 10 or phase >= 32 - 5 * remaining
                if self.arm == 'gripper':
                    request = self.event or age >= 8
                else:
                    request = .48 * (age - 8) + 8. * (score - .5) >= self.threshold
                cut = can_cut and (force or request)
        if cut:
            self.chunks += 1
            self.last = t
            self.event = False
        if t-self.last >= 10:
            raise RuntimeError('Attempted to reuse a spent OpenPI action chunk')
        return bool(cut)
