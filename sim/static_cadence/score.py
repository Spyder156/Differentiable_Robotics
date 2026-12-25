"""Audit all physical control prefixes, then compare completed cadence shards on matched tasks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def read(path,expected=None):
    with np.load(path) as v:
        n=int(v['steps']);c=v['cuts'];a=v['action'];p=v['plans']
        if n!=len(a) or len(c)!=len(p):raise ValueError('Trace length mismatch')
        t=np.arange(n);idx=np.searchsorted(c,t,side='right')-1
        if not np.array_equal(p[idx,t-c[idx]],a):raise ValueError('Wrong applied motor controls')
        if expected is not None and not np.array_equal(c,t[(t%16==0)|(t%16==expected)]):raise ValueError('Incorrect constant cadence')
        return dict(success=int(v['success']),steps=n,calls=len(c),reset=str(v['sim_digest']),camera=str(v['camera_digest']))


def score(study):
    root=study/'static_cadence'
    spec=json.loads((root/'protocol.json').read_text());rows=[];waves=[]
    for shard in range(3):
        cases=[r for r in spec['cases'] if r['shard']==shard]
        if not all((root/'native'/f't{r["task"]:02d}_i17_first{d}.npz').is_file() for r in cases for d in spec['modes']):continue
        waves.append(shard)
        for r in cases:
            stem=f't{r["task"]:02d}_i17_'
            arms={m:read(study/r['group']/'native'/(stem+m+'.npz')) for m in ('geometry','free','fixed8')}
            for d in spec['modes']:arms['first'+str(d)]=read(root/'native'/(stem+'first'+str(d)+'.npz'),d)
            if len({(v['reset'],v['camera']) for v in arms.values()})!=1:raise ValueError('Unmatched worlds')
            rows.append(dict(**r,arms=arms))
    if not rows:return
    modes=('geometry','free','fixed8','first9','first10')
    totals={m:{k:sum(r['arms'][m][k] for r in rows) for k in ('success','calls','steps')} for m in modes}
    contrasts={}
    for m in modes[1:]:
        diff=np.array([r['arms']['geometry']['success']-r['arms'][m]['success'] for r in rows])
        grouped=defaultdict(list)
        for d,r in zip(diff,rows):grouped[r['scene']].append(d)
        cell=[np.array(v) for v in grouped.values()]
        sums=np.array([v.sum() for v in cell]);sizes=np.array([len(v) for v in cell])
        picks=np.random.default_rng(252512).integers(0,len(cell),(15000,len(cell)))
        boot=sums[picks].sum(1)/sizes[picks].sum(1)
        contrasts[m]=dict(wins=int(sum(diff>0)),losses=int(sum(diff<0)),mean=float(diff.mean()),scene_95=np.quantile(boot,[.025,.975]).tolist())
    report=dict(n=len(rows),shards=waves,arms=totals,paired=contrasts,rows=rows)
    p=root/'results.json';temp=p.with_suffix('.part');temp.write_text(json.dumps(report,indent=2));temp.replace(p)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();score(a.study)
