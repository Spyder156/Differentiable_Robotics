"""Prepare small action-only packets with native-state and terminal-camera checksums."""
from pathlib import Path
import hashlib
import numpy as np
from results import OUT

dst=OUT/'replay_source';dst.mkdir(exist_ok=True)
def sha(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
for suite in ('spatial','object','goal'):
    for task in (2,9):
        for mode in ('open','fresh','innovation'):
            name=f'{suite}_{task}_20_11_{mode}_0.npz';p=OUT/'native'/name
            with np.load(p) as r:np.savez_compressed(dst/name,**{k:r[k] for k in ('suite','task','init','start','camera','mode','success','applied')},
                source=name,qhash=sha(r['q']),terminal_hash=sha(r['rgb'][-1]))
