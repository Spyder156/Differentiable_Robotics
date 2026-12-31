"""Audit paired command queues, native reaches and clustered task outcomes."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit import check,comparison
from queue_protocol import QROOT,conditions,roster
from register import ROOT,sha,seal


def diagnostics(path):
    with np.load(path) as z:
        at=z['choice_time'];free=at & (np.arange(len(at))%20<15);dw=z['age_before']-z['phase_before']
        wall=z['wall_margin'];queue=z['queue_margin'];delta=(wall>0)!=(queue>0)
        assert np.all(dw[at]>=0) and np.isfinite(wall[at]).all() and np.isfinite(queue[at]).all()
        assert np.array_equal(wall[at&(dw==0)],queue[at&(dw==0)])
        used=wall if str(z['arm']).startswith('wall') else queue
        tick=np.arange(len(at));launch=(at&((used>0)|(tick%20==15)))|(tick%20==0)
        np.testing.assert_array_equal(np.flatnonzero(launch),z['launch'])
        return dict(id=str(z['id']),choice_opportunities=int(at.sum()),unforced=int(free.sum()),
            behind=int((free&(dw>0)).sum()),flipped=int((delta&free).sum()),
            wait_to_cut=int((free&(wall<=0)&(queue>0)).sum()),cut_to_wait=int((free&(wall>0)&(queue<=0)).sum()),
            max_lag=float(dw[at].max(initial=0.)),sum_lag=float(dw[free].sum()),
            first_flip=int(tick[free&delta][0]) if np.any(free&delta) else None)


def audit(stage):
    base=QROOT/stage;receipt=json.loads((base/'collected.json').read_text());files={};result=defaultdict(list);checks={};comp={};pairs=[]
    assert receipt['transport']==sha(base/'transport.jsonl') and receipt['lock']==sha(base/'lock.json')
    for l in (base/'transport.jsonl').read_text().splitlines():
        line=json.loads(l);p=base/line['name'];assert line['sha']==sha(p) and p.stat().st_size==line['size'];files[line['name']]=line['sha']
        r=check(p,receipt['lock']);result[r['arm']].append(r);checks.setdefault(r['arm'],[]).append(diagnostics(p))
        if stage=='shadow':
            parent=ROOT/'learned/branches'/(r['id']+'_geom-weighted11.npz')
            with np.load(p)as z,np.load(parent)as t:
                same={k:np.array_equal(z[k],t[k],equal_nan=True) if z[k].dtype.kind in 'f' else np.array_equal(z[k],t[k]) for k in ('initial','q','a','front_hash','wrist_hash','score','choice','launch','proposal','goal')}
                pairs.append(dict(id=r['id'],fields=same,original=sha(parent)))
    assert len(files)==len(roster(stage))*len(conditions(stage))==receipt['count']
    if stage=='test':
        for a,b in [('queue_original','wall_original'),('queue_geomfit','queue_fixedfit'),('queue_original','queue_normal'),('queue_geomfit','queue_normal'),('queue_geomfit','queue_original')]:
            aa=sorted(result[a],key=lambda r:r['id']);bb=sorted(result[b],key=lambda r:r['id']); assert [r['id']for r in aa]==[r['id']for r in bb]
            for ra,rb in zip(aa,bb):
                fields={k:ra[k]==rb[k] for k in ('initial','front0','wrist0','q0_hash')};pairs.append(dict(id=ra['id'],a=a,b=b,fields=fields))
            for tag,ids in [('all',list(range(len(aa)))),('new_short',[i for i,r in enumerate(aa) if r['task']>=6 and r['suite']!='10']),('familiar',[i for i,r in enumerate(aa)if r['suite']!='10']),('long',[i for i,r in enumerate(aa)if r['suite']=='10'])]:
                comp[f'{a}__{b}__{tag}']=comparison([aa[i]for i in ids],[bb[i]for i in ids])
    totals={}
    for arm,rs in checks.items():
        totals[arm]={k:sum(r[k] for r in rs)for k in ('choice_opportunities','unforced','behind','flipped','wait_to_cut','cut_to_wait','sum_lag')}
        totals[arm].update(trajectories=len(rs),with_flip=sum(r['flipped']>0 for r in rs),goals=sum(r['success']for r in result[arm]))
    out=dict(stage=stage,native_sha=files,rows=result,queue_diagnostics=checks,totals=totals,comparisons=comp,pairs=pairs)
    seal(base/'verified.json',out);return out

if __name__=='__main__':
    import sys
    result=audit(sys.argv[1]);print(result['totals'])
