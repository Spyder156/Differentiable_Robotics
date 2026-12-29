"""A constrained tracking law for the frozen ACT's complete ordered translation path."""
import numpy as np


def sample_path(path, phase):
    position = np.arange(10) * phase
    lower = position.astype(int)
    alpha = (position-lower)[:,None]
    return path[...,lower,:]*(1-alpha)+path[...,lower+1,:]*alpha


def predictors(plan, velocity):
    """At plan launch, estimate the path ordinary execution will produce without later sensors."""
    # Three source-fitted coordinates shared across tasks for each predictor term.
    shape = plan.shape[:-2]+(10,3)
    cumulative = np.zeros(shape)
    cumulative[...,1:,:] = plan[...,:9,:].cumsum(axis=-2)
    previous = np.zeros(shape)
    previous[...,1:,:] = plan[...,:9,:]
    age = np.arange(10).reshape((1,)*(len(shape)-2)+(10,1))
    inertial = velocity[...,None,:] * (1 - np.exp(-age/2))
    return np.concatenate((cumulative,previous,inertial),axis=-1)


def command(mode, base, reference, estimated, measured):
    u=base.copy()
    if mode=="live_feedback":
        u[:3]=np.clip(u[:3]+(reference-measured)/.05,-1,1)
    elif mode=="predicted_feedback":
        u[:3]=np.clip(u[:3]+(reference-estimated)/.05,-1,1)
    elif mode!="base":
        raise ValueError(mode)
    return u
