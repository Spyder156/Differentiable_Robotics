"""Verify the locked timestamps, source pairing and action-weighting comparison."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,obj):
    p=path.with_suffix('.part');p.write_text(json.dumps(obj,indent=2));p.replace(path)
def contrast(x,y):
    d=np.asarray(x)-np.asarray(y);rng=np.random.default_rng(19);idx=rng.integers(0,len(d),(20000,len(d)))
    return dict(delta=float(d.mean()),tasks=len(d),task_interval95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
                lower=int((d<0).sum()),higher=int((d>0).sum()))
def main():
    root=Path(sys.argv[1]);sources=json.loads((root/'features.ready.json').read_text())
    verified={};summaries={}
    for arm,sub in [('primary','models'),('frame','weighting/frame'),('chunk','weighting/chunk')]:
        block={}
        for seed in (11,22,33):
            for budget in (300,1800,5400):
                base=root/sub;stem=f'{seed}_{budget}'
                p=base/('intention_'+stem+'.json');m=json.loads(p.read_text());wc=base/('command_'+stem+'.pt');wi=base/('intention_'+stem+'.pt')
                assert m['weights']==digest(wc)==digest(wi)
                assert m['source']==sources['source'] and m['parent']==sources['parent']
                assert m['validation']['n_blocks'] and m['actual_updates']==budget and m['seed']==seed
                assert all(x>0 for x in m['gradients'].values())
                verified[f'{arm}_{stem}']=dict(weights=m['weights'],draws=m['draw_sha256'],gradients=m['gradients'],seconds=m['seconds'])
                block[(seed,budget)]=m
        summaries[arm]=block
    schedules=set()
    for seed in (11,22,33):
        for step in (300,1800,5400):
            mm=[summaries[k][(seed,step)] for k in summaries]
            assert len({m['draw_sha256'] for m in mm})==1
            assert len({m['schedule_sha256'] for m in mm[1:]})==1
            schedules.add(mm[1]['schedule_sha256'])
    assert len(schedules)==1
    f=root/'weighting/frozen_schedule.npz'
    with np.load(f) as z:
        x=z['cut'];counts={str(v):int((x==v).sum()) for v in range(5,16)}
        assert x.min()>=5 and x.max()<=15 and len(x)==len(set(zip(z['episode'],z['begin'])))
        assert next(iter(schedules))==hashlib.sha256((x-5).tobytes()).hexdigest()
    comparisons={}
    for budget in (300,1800,5400):
        inner={}
        for arm in ('primary','frame','chunk'):
            sch='geometry' if arm=='primary' else 'pinned'
            t=sorted(summaries[arm][(11,budget)]['validation']['per_instruction'],key=int)
            def val(which,metric,kind,sched):
                return np.mean([[summaries[which][(s,budget)]['validation']['per_instruction'][task][kind+'_'+sched+'_'+metric] for task in t] for s in (11,22,33)],0)
            for metric in ('arm_mae','jaw_error'):
                a=val(arm,metric,'intention',sch);b=val(arm,metric,'command',sch)
                inner[arm+'_intention_minus_command_'+metric]=dict(intention=float(a.mean()),command=float(b.mean()),**contrast(a,b))
                for kind in ('intention','command'):
                    if arm=='chunk':inner[kind+'_chunk_minus_frame_'+metric]=contrast(val('chunk',metric,kind,sch),val('frame',metric,kind,sch))
        comparisons[str(budget)]=inner
    atomic(root/'fitting_comparison.json',comparisons)
    atomic(root/'training_verified.json',dict(models=len(verified),exposures=len(set(r['draws'] for r in verified.values())),source_episodes=len(sources['files']),
           source_parent=sources['parent'],weighting_table=digest(f),cuts=counts,model_receipts=verified,contrasts=digest(root/'fitting_comparison.json')))
if __name__=='__main__':main()
