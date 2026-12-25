"""Score only complete five-arm matched waves of horizon-conditioned native trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


NAMES=['geometry','free','fixed','alternate_matched','alternate_ten']


def run(root):
    bank={}
    for path in sorted((root/'native').glob('*.npz')):
        with np.load(path) as z:
            key=(int(z['seed']),int(z['init']),str(z['suite']),int(z['task']))
            name=str(z['name']);steps=int(z['steps']);cuts=z['cuts']
            if name not in NAMES or not (len(z['action'])==len(z['q'])==steps):raise ValueError(path)
            assert all(np.count_nonzero((cuts>=20*i)&(cuts<20*i+20))==2 for i in range(steps//20))
            assert name not in bank.setdefault(key,{})
            bank[key][name]=(bool(z['success']),len(cuts),steps,(str(z['start_hash']),str(z['sim_digest'])))
    result=[]
    for seed,init in sorted({k[:2] for k in bank}):
        keys=[(seed,init,s,t) for s in ('spatial','object','goal','10') for t in (0,2,4,6,8)]
        if not all(set(bank.get(k,{}))==set(NAMES) for k in keys):continue
        for k in keys:
            assert len({v[3] for v in bank[k].values()})==1
        for group in ('familiar','heldout'):
            use=[k for k in keys if (k[2]=='10')==(group=='heldout')]
            arms={}
            for name in NAMES:
                data=[bank[k][name] for k in use]
                arms[name]=dict(success=sum(int(r[0]) for r in data),n=len(data),calls=sum(r[1] for r in data),
                                steps=sum(r[2] for r in data))
            result.append(dict(seed=seed,init=init,cohort=group,arms=arms))
    state=dict(complete=result,total_files=sum(len(v) for v in bank.values()))
    p=root/'native_summary.json';temp=p.with_suffix('.part');temp.write_text(json.dumps(state,indent=2));temp.replace(p)
    print('complete cohort sections',len(result),'files',state['total_files'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();run(a.root)
