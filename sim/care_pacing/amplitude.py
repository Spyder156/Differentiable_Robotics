"""Twenty-command stock execution with prescribed within-plan amplitude changes only."""
import numpy as np


def advance_amplitude(plan,phase,rate,previous):
    if phase!=int(phase) or not 0<=phase<len(plan) or rate not in (0.,.5,1.):
        raise ValueError((phase,rate))
    action=np.asarray(plan[int(phase)],dtype=np.float32).copy()
    # The OSC incremental axis-angle scales along its same rotation axis at a single wall tick.
    action[:6]*=rate
    return action,phase+1.
