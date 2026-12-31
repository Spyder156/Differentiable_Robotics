"""Replay the actual unconsumed command queue at each of a turn's three sensor times."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from phase import advance


def queue_at(plan, wall, phase, remaining, speed, previous):
    # The first populated slot uses the same absolute phase coordinate as training.
    # Keep the ordered commands due for the remainder of a committed pulse, then unit advance.
    mask = np.arange(len(plan)) >= int(phase)
    if phase == wall and remaining == 0:
        return plan, mask
    queue = np.zeros_like(plan)
    for j in range(int(phase), len(plan)):
        rate = speed if remaining > 0 else 1.
        # A fractional last cell contributes its actual residual displacement once.
        rate = min(rate, len(plan) - phase)
        if rate == 0 and not remaining:
            mask[j:] = False
            break
        command, phase = advance(plan, phase, rate, previous)
        queue[j] = command
        previous = command
        remaining -= int(remaining > 0)
    return queue, mask


@torch.inference_mode()
def paired_geometry(clock, history, language, held, age, states, original, verify_normal=False):
    wall = original(clock, history, language, held, age)
    lags = [max(0, age - lag) for lag in (4, 2, 0)]
    entries = [states[t] for t in lags]
    if not verify_normal and all(ph == t and (rem == 0 or speed == 1) for t,(ph,rem,speed,prev) in zip(lags,entries)):
        return wall, wall
    cols = [torch.stack(c)[None] for c in zip(*history)]
    hidden = clock.encode_tokens(*cols, language)
    indices = [max(0,len(history)-1-age+t) for t in lags]
    queues, masks = zip(*(queue_at(held, t, *entry) for t,entry in zip(lags,entries)))
    d = hidden.device
    applied = torch.as_tensor(np.stack(queues),device=d)
    mask = torch.as_tensor(np.stack(masks),device=d)
    order = torch.cat((clock.norm('a',applied)*mask[...,None],mask[...,None]),-1).flatten(-2)
    # The age features consumed by the plan encoder report actual consumed phase. Its explicit
    # elapsed-time renewal prior remains measured in physical ticks, exactly as in the wall control.
    consumed = torch.as_tensor([e[0]/len(held) for e in entries],dtype=hidden.dtype,device=d)
    enc = clock.plan(torch.cat((order,consumed[:,None],(1-consumed)[:,None]),-1)[None,None])
    x = hidden[:,indices][:,None]
    path = x + clock.path(torch.cat((x, enc),dim=-1))
    axis = F.normalize(clock.direction(enc[:,:,-1]+.5*(path[:,:,0]+path[:,:,1])).float(),dim=-1)[0,0]
    p = path[0,0].float()
    delta = F.normalize(p[2]-p[1],dim=-1,eps=1e-5)-F.normalize(p[1]-p[0],dim=-1,eps=1e-5)
    signed = delta @ axis
    margin = math.sqrt(len(axis))*signed + clock.offset + .20*(age-10) - clock.threshold
    derived=dict(path=p.cpu().numpy(),delta=delta.cpu().numpy(),axis=axis.cpu().numpy(),mixed=hidden[0,-1].cpu().numpy(),bend=float(delta.norm()),signed=float(signed),margin=float(margin))
    return wall,derived
