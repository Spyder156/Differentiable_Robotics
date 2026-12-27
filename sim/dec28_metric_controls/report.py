"""Report matched fixed-clock trials and spectrum-preserving control contrasts."""
import argparse
import json
from pathlib import Path
import numpy as np


def measure(root):
    if (root/'summary.json').is_file():return
    spec=json.loads((root/'protocol.json').read_text())
    arms=spec['anchors']+spec['new_arms']
    if not all(len(list((root/'trials'/k).glob('*.json')))==96 for k in arms):return
    rates={};clusters={};resets={};events={}
    cases=[(c['suite'],c['task'],c['init'],s) for c in spec['cases'] for s in spec['seeds']]
    groups=sorted({k[:2] for k in cases});seed_ids=np.array([k[-1] for k in cases]);x=np.arange(len(cases))
    for k in arms:
        table={}
        for p in sorted((root/'trials'/k).glob('*.json')):
            r=json.loads(p.read_text());key=r['suite'],r['task'],r['init'],r['seed']
            if key in table:raise ValueError('Duplicate case')
            if not np.array_equal(r['cut'],np.arange(0,r['ticks'],8)):raise ValueError('Unexpected clock '+str(p))
            sig=(r['initial'],r['camera']);original=resets.setdefault(key[:3],sig)
            if sig!=original:raise ValueError('Unmatched native reset')
            table[key]=int(r['success'])
        a=np.array([table[c] for c in cases]);events[k]=a
        rates[k]=dict(success=int(a.sum()),n=len(a),per_seed={str(s):int(a[seed_ids==s].sum()) for s in spec['seeds']})
        clusters[k]=np.array([a[[c[:2]==g for c in cases]].mean() for g in groups])
    clusters['permutation_mean']=(clusters['permutation_a']+clusters['permutation_b'])/2
    idx=np.random.default_rng(4127).integers(len(groups),size=(12000,len(groups)));pairs={}
    for k in ['permutation_mean','permutation_a','permutation_b','whitened','fixed','appearance','misaligned']:
        d=clusters['native']-clusters[k]
        v=dict(difference=float(d.mean()),interval=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),task_differences=dict(zip([f'{s}_{t}' for s,t in groups],d.tolist())))
        if k in events:
            a=events['native']-events[k];v.update(gains=int((a>0).sum()),losses=int((a<0).sum()))
        pairs['native_minus_'+k]=v
    tmp=root/'summary.part';tmp.write_text(json.dumps(dict(tasks=len(groups),initial_states=len(resets),fit_seeds=spec['seeds'],rates=rates,contrasts=pairs),indent=1,allow_nan=False));tmp.replace(root/'summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);measure(p.parse_args().folder)
