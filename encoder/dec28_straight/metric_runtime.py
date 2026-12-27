"""Transport Euclidean geometry through the exact fitted per-cell PCA whitening."""
from pathlib import Path
import numpy as np
import torch


def inverse_whitening(projection,source,device='cpu',global_normalize=True):
    first=0 if source=='raw' else 2 if source=='inertia' else None
    if first is None:raise ValueError(source)
    with np.load(projection) as f:
        scene=1/np.linalg.norm(f[f'basis{first}'],axis=0)
        patch=1/np.linalg.norm(f[f'basis{first+1}'],axis=0)
    scales=np.vstack([scene,np.broadcast_to(patch,(16,len(patch)))])
    if global_normalize:
        # A single scalar changes every position and axis equally. It preserves angles.
        scales=scales/np.sqrt(np.mean(scales**2))
    return torch.tensor(scales,device=device,dtype=torch.float32)


def native_coordinates(whitened,scales):
    return whitened*scales


def native_turn(whitened,scales):
    """Return full 544D temporal turn loss at every interior frame [...,time-2]."""
    z=(whitened*scales).flatten(-2);v=z.diff(dim=-2)
    return 1-torch.nn.functional.cosine_similarity(v[...,:-1,:],v[...,1:,:],dim=-1,eps=1e-8)

