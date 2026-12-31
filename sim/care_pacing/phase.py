"""Integrate a fractional span of released OSC_POSE commands in world coordinates."""
import numpy as np
from scipy.spatial.transform import Rotation


def advance(plan, phase, delta, previous):
    """Return the applied native 7-vector and the updated phase. Jaw is zero-order held."""
    plan = np.asarray(plan, dtype=np.float32)
    end = phase + delta
    if delta not in (0, .5, 1) or phase < 0 or end > len(plan):
        raise ValueError((phase, delta, len(plan)))
    if delta == 0:
        command = np.zeros(7, dtype=np.float32)
        command[6] = previous[6]
        if abs(command[6]) != 1:
            raise ValueError('A hold needs the previously applied jaw command')
        return command, phase
    if phase == int(phase) and delta == 1:
        return plan[int(phase)].copy(), end
    command = np.zeros(7, dtype=np.float32)
    rotation = Rotation.identity()
    for j in range(int(phase), int(np.ceil(end))):
        fraction = min(j+1, end)-max(j, phase)
        command[:3] += fraction*plan[j,:3]
        rotation = Rotation.from_rotvec(.5*fraction*plan[j,3:6]) * rotation
    command[3:6] = np.clip(rotation.as_rotvec()/.5, -1, 1)
    command[6] = plan[int(phase),6]
    return command, end
