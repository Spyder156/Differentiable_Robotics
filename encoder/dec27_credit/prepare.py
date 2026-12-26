"""Strip archived native paired rollouts to the causal history, plan and two observed rewards."""
import argparse
from pathlib import Path
import numpy as np


def pack(src, out):
    rows = []
    for path in sorted((src / 'pairs').glob('*.npz')):
        with np.load(path, allow_pickle=False) as f:
            reached = bool(str(f['digest']))
            prefix = f['obs'][-16:]
            x = np.concatenate([np.repeat(prefix[:1], 16-len(prefix), axis=0), prefix])
            plan = f['proposed_plan']
            if reached:
                if plan.shape != (10,7):
                    raise ValueError(f'Missing issued plan at {path}')
                base = int(f['base'])
                for arm in (0,1):
                    np.testing.assert_allclose(f[f'action{arm}'][base:base+6],plan[:6],rtol=0,atol=0)
            elif f['success'][0] != f['success'][1]:
                raise ValueError('Pre-decision outcomes differ')
            rows.append(dict(key=path.stem,split=str(f['split']),group=f"{str(f['suite'])}/{int(f['task'])}",
                             reached=reached,x=x,p=plan if reached else np.zeros((10,7)),success=f['success'],
                             steps=f['steps'],utility=f['utility']))
    if len(rows)!=190:
        raise ValueError('Incomplete registered cohort')
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,**{key:np.stack([r[key] for r in rows]) for key in rows[0]})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('src',type=Path);cli.add_argument('out',type=Path)
    args=cli.parse_args();pack(args.src,args.out)
