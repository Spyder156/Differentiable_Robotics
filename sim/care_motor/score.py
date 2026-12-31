"""Score official goals on paired starts and audit native cadence, weights and command history."""
import hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np

def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):digest.update(chunk)
    return digest.hexdigest()
def stats(allrows):
    result={}
    for split in ('familiar','excluded'):
        rows=[r for r in allrows if (r['suite']=='10')==(split=='excluded')]
        if not rows: continue
        arms=list(rows[0]['arms'])
        pairs={}
        for name in arms:
            base='stock'
            d=np.array([r['arms'][name]['success']-r['arms'][base]['success'] for r in rows])
            groups=defaultdict(list)
            for r,x in zip(rows,d):groups[(r['suite'],r['task'])].append(x)
            task=np.array([np.mean(v) for v in groups.values()])
            rng=np.random.default_rng(194)
            ci=np.quantile(rng.choice(task,(10000,len(task)),replace=True).mean(1),[.025,.975])
            pairs[name]=dict(success=sum(r['arms'][name]['success'] for r in rows),n=len(rows),gains=int((d>0).sum()),losses=int((d<0).sum()),
                             calls=sum(r['arms'][name]['calls'] for r in rows),ticks=sum(r['arms'][name]['ticks'] for r in rows),
                             equal_task_delta=float(task.mean()),task_interval=ci.tolist())
        result[split]=pairs
    return result
def main(root):
    ref={};fits={}; groups=defaultdict(dict)
    for seed in (11,22,33):
        for arm in ('stock','sensory','residual'):
            path=root/'runs'/f'{arm}_{seed}'/'step4800.msgpack'
            rec=json.loads(path.with_suffix('.json').read_text())
            assert sha(path)==rec['sha256'] and json.loads((path.parent/'parity.json').read_text())['stock_delta']==0
            ref[seed,arm]=rec['sha256'];ref[seed,'parent']=rec['parent']; fits[seed,arm]=rec
        ref[seed,'blind_plan']=ref[seed,'sensory']
        assert len({fits[seed,arm]['draw'] for arm in ('stock','residual','sensory')})==1
        for path in sorted((root/'native'/str(seed)).glob('*.npz')):
            with np.load(path) as z:
                case=json.loads(str(z['case']));name=str(z['variant']);a=z['a'];starts=z['start'];plan=z['plans'];ticks=np.arange(len(a))
                assert str(z['model_sha'])==ref[seed,name] and np.array_equal(starts,np.arange(0,len(a),8))
                assert np.array_equal(a,plan[ticks//8,ticks%8])
                groups[seed,case['suite'],case['task'],case['init']][name]=dict(initial=z['initial'].tolist(),success=int(z['success']),calls=len(starts),ticks=len(a),sha=sha(path))
    rows=[]
    for (seed,suite,task,init),arms in sorted(groups.items()):
        assert len(arms)==5 and len({tuple(a['initial']) for a in arms.values()})==1
        rows.append(dict(seed=seed,suite=suite,task=task,init=init,arms=arms))
    assert len(rows)==240 and sum(x['suite']=='10' for x in rows)==60
    data=dict(rows=rows,score=stats(rows),fit={f'{s}_{a}':v for (s,a),v in fits.items()},per_seed={s:stats([r for r in rows if r['seed']==s]) for s in (11,22,33)})
    out=root/'scores.json';out.write_text(json.dumps(data,indent=2)+'\n')
    (root/'verified.json').write_text(json.dumps(dict(native=1200,paired_starts=240,distinct_starts=80,fit_seeds=3,score_sha=sha(out)),indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
