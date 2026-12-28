"""Pack the exact registered full-width INERTIA windows without copying camera pixels."""
import argparse
from pathlib import Path
import numpy as np

def pack(path,dest):
    cols={k:[] for k in ('z','q','prev','actions','index')}
    for i in range(40):
        with np.load(path/f'task_{i}.npz') as f:
            for k in cols:cols[k].append(f[k])
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.with_suffix('.part').open('wb') as out:np.savez_compressed(out,**{k:np.concatenate(v) for k,v in cols.items()})
    dest.with_suffix('.part').replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('shards',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();pack(a.shards,a.dest)
