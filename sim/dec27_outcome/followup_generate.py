"""Generate only the previously reserved four layouts for the second diagnostic."""
from pathlib import Path
import sys
import numpy as np
from collect import Instrument
root,identity,j=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]);env=Instrument(identity);dst=root/'native';dst.mkdir(parents=True,exist_ok=True)
try:
    for g in range(46,50):
        for r in range(4):
            for s in range(3):
                if (12*g+3*r+s)%2!=j:continue
                p=dst/f'g{g}_r{r}_s{s}.npz'
                if p.exists():continue
                with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**env.episode(g,r,s))
                p.with_suffix('.part').replace(p)
finally:env.env.close()
