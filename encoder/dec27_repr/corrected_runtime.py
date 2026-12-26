"""Fixed-time self-command and proprioception-only deployment controls."""
import numpy as np
from runtime import ReprMotor


class CorrectedMotor(ReprMotor):
    def __init__(self,path,projection,language_npz,device='cuda'):
        from pathlib import Path
        super().__init__(path,projection,language_npz,device);self.variant=Path(path).parent.name
        if self.variant not in ('no_previous','own_previous'):raise ValueError(self.variant)

    def step(self,visual,q,prev):
        if self.variant=='no_previous':prev=np.zeros(7,dtype='float32')
        return super().step(visual,q,prev)

