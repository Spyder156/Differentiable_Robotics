"""Measure the contributions of bend size and bend direction on the arrived 96-D paths."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from audit import write
from statistics import arm


def unit(x):return x/np.maximum(1e-5,np.linalg.norm(x,axis=-1,keepdims=True))


def parts(path):
    with np.load(path) as d:
        if 'candidate_tick'not in d:return None
        t=d['candidate_tick'].astype(int);v=d['candidate_surface'].astype('f');axis=d['candidate_axis'].astype('f');cuts=d['launch'];prev=cuts[np.searchsorted(cuts,t,side='left')-1];age=t-prev
        change=unit(v[:,2]-v[:,1])-unit(v[:,1]-v[:,0]);size=np.linalg.norm(change,axis=-1)
        direction=(change*axis).sum(1)/np.maximum(size,1e-8)
        return dict(age=age,size=size,direction=direction,truth=d['candidate_replay'].astype('f'),threshold=d['candidate_threshold'].astype('f'),y=np.isin(t,cuts),case=str(d['id']),task=(str(d['suite']),int(d['task'])))


def summarize(raw):
    eligible=sum(len(r['y'])for r in raw);n_yes=sum(int(r['y'].sum())for r in raw)
    return dict(eligible=eligible,elected=n_yes,trials=len(raw),tasks=len({r['task']for r in raw}))


def compare(refs,rows,offset):
    orig=summarize(rows);source_age=np.concatenate([r['age']for r in refs]);med={};fallback=[]
    for name in ('size','direction'):
        values=np.concatenate([r[name]for r in refs]);med[name]={}
        for a in range(3,20):
            sub=values[source_age==a]
            if not len(sub):fallback.append(a);sub=values
            med[name][a]=float(np.median(sub))
    data={key:np.concatenate([r[key]for r in rows])for key in ('age','size','direction','truth','threshold','y')};s=data['size'];o=data['direction'];age=data['age'];score=data['truth'];cut=data['threshold'];truth=data['y']
    preserved=math.sqrt(96)*s*o
    olds=np.array([med['size'][int(a)]for a in age]);oldo=np.array([med['direction'][int(a)]for a in age]);duration=.2*(age-10)
    replay=offset+duration+preserved
    assays=dict(freeze_bend_magnitude=score+math.sqrt(96)*(olds-s)*o,freeze_bend_alignment=score+math.sqrt(96)*s*(oldo-o),
        freeze_both=score+math.sqrt(96)*olds*oldo-preserved,neutralize_elapsed_age=score-duration,fp16_reconstruction=replay)
    results={}
    for key,v in assays.items():
        new=v>cut
        results[key]=dict(elected=int(new.sum()),original_elections_removed=int((truth&~new).sum()),new_elections_added=int((~truth&new).sum()),
            candidate_flip_fraction=float(np.mean(new!=truth)),election_retention=float(np.sum(new&truth)/truth.sum()) if truth.any()else None)
    def median(a,m):return float(np.median(a[m])) if m.any()else None
    return dict(**orig,training_offset=offset,source_age_medians=med,fallback_ages=sorted(set(fallback)),
        median_bend_magnitude_at_elected=median(s,truth),median_bend_magnitude_at_wait=median(s,~truth),
        median_bend_alignment_at_elected=median(o,truth),median_bend_alignment_at_wait=median(o,~truth),
        reconstruction_abs_error_p95=float(np.quantile(np.abs(replay-score),.95)),reconstruction_abs_error_max=float(np.max(np.abs(replay-score))),fixed_history=results,
        source_ids=[r['case']for r in refs],case_ids=[r['case']for r in rows])


def run(root):
    import torch
    result={};offsets={}
    for d in sorted(root.rglob('trials')):
        folder=d.parent;names=folder.relative_to(root).parts
        if 'final'not in names and 'stress'not in names:continue
        family=names[0]if names[0]in ('intact','reserve','bridge')else 'compact';step=names[-1]
        if names[0]in('native_rate','rate_replication'):qual=root/'native_rate/source_check'/step/'trials'
        elif names[0]=='reserve':qual=root/'intact/qualification'/step/'trials'
        else:qual=folder.parent.parent/'qualification'/step/'trials'
        for sub in sorted(d.iterdir()):
            m,seed,c=arm(sub.name)
            if m!='turn' or c!='live':continue
            files=sorted(sub.glob('*.npz'));sources=sorted((qual/sub.name).glob('*.npz'))
            if len(sources)!=6 or not files:continue
            key=family,step,seed
            if key not in offsets:
                repo=root.parent/({'compact':'','intact':'intact','reserve':'intact','bridge':'bridge'}[family])/'models'/f'turn_{seed}_{step}.pt'
                ck=torch.load(repo,map_location='cpu',weights_only=True,mmap=True);offsets[key]=float(ck['state']['offset']);del ck
            refs=[parts(p)for p in sources];vals=[parts(p)for p in files]
            refs=[r for r in refs if r is not None];vals=[r for r in vals if r is not None]
            if refs and vals:result['/'.join((*names,sub.name))]=compare(refs,vals,offsets[key])
    write(root/'gate_components.json',dict(scope='Descriptive counterfactuals on observed trajectories. Source medians replace either the size of the tangent change or its alignment with the learned axis at the same elapsed age. The observed history and other component are held fixed. No new actions, task outcomes or prospective policy claims. Quantized reconstruction is checked against the unrounded live score.',groups=result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
